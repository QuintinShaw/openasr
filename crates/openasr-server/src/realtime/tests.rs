//! Unit tests for the realtime module. Pure code-motion from `realtime.rs`.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use sha2::{Digest, Sha256};

use super::*;
use crate::routes::transcription::{
    resolve_execution_route_for_target, validate_native_runtime_pack,
};
use crate::{NativeExecutionSupervisor, PairingCredentialState};
use std::path::PathBuf;

fn test_distribution() -> DistributionContext {
    let temp = tempfile::tempdir().unwrap();
    let openasr_home = temp.path().to_path_buf();
    openasr_core::prepare_user_data(&openasr_home).unwrap();
    std::mem::forget(temp);
    DistributionContext::new(crate::DistributionRuntime {
        openasr_home: Some(openasr_home),
        catalog_url: None,
        catalog_local_override: None,
    })
}

async fn collect_events(
    receiver: &mut mpsc::Receiver<RealtimeEventEnvelope>,
) -> Vec<RealtimeEventEnvelope> {
    let mut events = Vec::new();
    while let Ok(event) = receiver.try_recv() {
        events.push(event);
    }
    events
}

struct EnvVarGuard {
    key: &'static str,
    previous: Option<String>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
        let previous = std::env::var(key).ok();
        unsafe { std::env::set_var(key, value) };
        Self { key, previous }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match self.previous.take() {
            Some(value) => unsafe { std::env::set_var(self.key, value) },
            None => unsafe { std::env::remove_var(self.key) },
        }
    }
}

fn isolate_openasr_device() -> crate::OpenasrDeviceEnvGuard {
    crate::OpenasrDeviceEnvGuard::unset()
}

fn test_native_streaming_worker_key(name: &str) -> NativeStreamingWorkerKey {
    NativeStreamingWorkerKey::new(
        PathBuf::from(format!("/test/native-streaming/{name}")),
        openasr_core::NativeAsrHardwareTarget::Cpu,
        None,
    )
}

#[test]
fn native_streaming_worker_key_canonicalizes_existing_pack_paths() {
    let temp = tempfile::tempdir().unwrap();
    let pack_dir = temp.path().join("pack");
    fs::create_dir_all(&pack_dir).unwrap();
    let raw_pack_dir = pack_dir.join("..").join("pack");

    let key_from_raw = NativeStreamingWorkerKey::new(
        raw_pack_dir,
        openasr_core::NativeAsrHardwareTarget::Accelerated,
        Some(4),
    );
    let key_from_canonical = NativeStreamingWorkerKey::new(
        pack_dir.canonicalize().unwrap(),
        openasr_core::NativeAsrHardwareTarget::Accelerated,
        Some(4),
    );

    assert_eq!(key_from_raw, key_from_canonical);
    assert_eq!(
        key_from_raw.model_pack_path,
        pack_dir.canonicalize().unwrap()
    );
}

#[test]
fn partial_prefix_wer_scores_first_partial_against_final_prefix() {
    assert_eq!(
        openasr_core::word_prefix_error_rate("And so.", "And so, my fellow Americans, ask not.")
            .unwrap(),
        0.0
    );
    assert_eq!(
        openasr_core::word_prefix_error_rate("Answer.", "And so, my fellow Americans, ask not.")
            .unwrap(),
        1.0
    );
}

fn remote_compute_headers(token: Option<&str>) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        crate::REMOTE_COMPUTE_HEADER,
        crate::REMOTE_COMPUTE_CLIENT_VALUE.parse().unwrap(),
    );
    if let Some(token) = token {
        headers.insert(
            axum::http::header::AUTHORIZATION,
            format!("Bearer {token}").parse().unwrap(),
        );
    }
    headers
}

#[test]
fn realtime_remote_compute_history_skip_requires_paired_device_token() {
    let headers = remote_compute_headers(None);

    assert!(
        should_record_history_for_headers(&headers, &ServerAuth::disabled()),
        "remote-compute header alone must not suppress server realtime history"
    );
    assert!(
        should_record_history_for_headers(
            &remote_compute_headers(Some("remote-secret")),
            &ServerAuth::bearer("remote-secret")
        ),
        "static bearer auth is not a paired remote-compute client"
    );
    assert!(
        should_record_history_for_headers(
            &remote_compute_headers(Some("admin-secret")),
            &ServerAuth::pairing("admin-secret")
        ),
        "pairing admin token is not a paired remote-compute client"
    );

    let auth = ServerAuth::pairing("admin-secret");
    let request = auth.create_pairing_request("Test Desktop").unwrap();
    auth.approve_pairing_request(&request.request_id).unwrap();
    let PairingCredentialState::Ready(credential) =
        auth.pairing_credential(&request.request_id).unwrap()
    else {
        panic!("expected approved pairing credential");
    };
    assert!(!should_record_history_for_headers(
        &remote_compute_headers(Some(&credential.bearer_token)),
        &auth
    ));
}

fn frame(seq: u64, start_ms: u64, sample: i16) -> RealtimeAudioFrame {
    RealtimeAudioFrame::new(
        seq,
        start_ms,
        RealtimeAudioFormat::pcm16_mono_16khz(),
        vec![sample; 320],
    )
    .unwrap()
}

fn pcm16_frame_bytes(sample: i16) -> Vec<u8> {
    std::iter::repeat_n(sample.to_le_bytes(), 320)
        .flatten()
        .collect()
}

fn pcm16_samples_to_bytes(samples: &[i16]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect()
}

fn required_env_path(name: &str) -> PathBuf {
    let value = std::env::var(name).unwrap_or_else(|_| {
        panic!("{name} must point to a local file for this ignored smoke test")
    });
    let path = PathBuf::from(value);
    assert!(
        path.exists(),
        "{name} path does not exist: {}",
        path.display()
    );
    path
}

fn write_xasr_streaming_fixture_pack(path: &std::path::Path, model_id: &str) {
    let spec =
        openasr_core::testing::TinyGgufFixtureSpec::xasr_zipformer_oasr_v1_runtime_ready(model_id);
    openasr_core::testing::write_tiny_gguf_runtime_source(path, &spec)
        .expect("write xasr native streaming fixture pack");
}

fn write_qwen_streaming_fixture_pack(path: &std::path::Path, model_id: &str) {
    let spec =
        openasr_core::testing::TinyGgufFixtureSpec::qwen3_asr_oasr_v1_runtime_ready(model_id);
    openasr_core::testing::write_tiny_gguf_runtime_source(path, &spec)
        .expect("write qwen native streaming fixture pack");
}

fn write_moonshine_streaming_fixture_pack(path: &std::path::Path, model_id: &str) {
    let spec =
        openasr_core::testing::TinyGgufFixtureSpec::moonshine_oasr_v1_runtime_ready(model_id);
    openasr_core::testing::write_tiny_gguf_runtime_source(path, &spec)
        .expect("write moonshine native streaming fixture pack");
}

fn read_wav_mono_16k_pcm16(path: &std::path::Path) -> Result<Vec<i16>, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("could not read '{}': {error}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("'{}' is not a RIFF/WAVE file", path.display()));
    }

    let mut channels = None;
    let mut sample_rate = None;
    let mut bits_per_sample = None;
    let mut data = None;
    let mut i = 12;
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let size =
            u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]]) as usize;
        let start = i + 8;
        let end = start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && size >= 16 && end <= bytes.len() {
            channels = Some(u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]));
            sample_rate = Some(u32::from_le_bytes([
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]));
            bits_per_sample = Some(u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]));
        } else if id == b"data" && end <= bytes.len() {
            data = Some(&bytes[start..end]);
        }
        i += 8 + size + (size & 1);
    }

    if channels != Some(1) || sample_rate != Some(16_000) || bits_per_sample != Some(16) {
        return Err(format!(
            "'{}' must be 16 kHz mono PCM16 WAV (got channels={channels:?}, sample_rate={sample_rate:?}, bits={bits_per_sample:?})",
            path.display()
        ));
    }
    let data = data.ok_or_else(|| format!("'{}' has no data chunk", path.display()))?;
    Ok(data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(default)
}

#[test]
fn realtime_start_accepts_explicit_final_punctuation_policy() {
    for enabled in [false, true] {
        let start: StartSession =
            serde_json::from_value(serde_json::json!({ "punctuate": enabled })).unwrap();
        assert_eq!(start.punctuate, Some(enabled));
    }
    assert_eq!(
        serde_json::from_str::<StartSession>("{}")
            .unwrap()
            .punctuate,
        None
    );
    assert!(serde_json::from_str::<StartSession>(r#"{"punctuate":"false"}"#).is_err());
}

fn backend_job_for_test(id: &str) -> BackendJob {
    BackendJob {
        utterance_id: TranscriptUtteranceId(format!("utt_{id}")),
        start_ms: 0,
        end_ms: 20,
        segment_id: TranscriptSegmentId(format!("seg_{id}")),
        model_id: "whisper-large-v3-turbo".to_string(),
        language: None,
        task: None,
        prompt: None,
        phrase_bias: None,
        inference_threads: None,
        execution_target: None,
        word_timestamps: false,
        punctuate: true,
        display_name: "realtime-utterance.wav".to_string(),
        temp_wav: tempfile::NamedTempFile::new().unwrap(),
    }
}

/// Structural proof that `RealtimeBackendWorkItem::execution_context` is
/// required, not optional: this only compiles because the field's type is
/// the concrete `Arc<RequestExecutionContext>`. Never called; exists purely
/// so `cargo check`/`clippy` re-verify the contract on every build.
#[allow(dead_code)]
fn require_concrete_execution_context(_: Arc<openasr_core::RequestExecutionContext>) {}

#[allow(dead_code)]
fn assert_realtime_backend_work_item_requires_execution_context(item: RealtimeBackendWorkItem) {
    let RealtimeBackendWorkItem {
        execution_context, ..
    } = item;
    require_concrete_execution_context(execution_context);
}

fn work_item_for_test(session_key: &str, id: &str) -> RealtimeBackendWorkItem {
    let (result_sender, _result_receiver) = mpsc::channel(4);
    RealtimeBackendWorkItem {
        session_key: session_key.to_string(),
        job: backend_job_for_test(id),
        result_sender,
        cancelled: Arc::new(AtomicBool::new(false)),
        execution_context: Arc::new(openasr_core::RequestExecutionContext::uncancellable(
            "test fixture",
        )),
    }
}

/// `cancel_backend_jobs` must flip the same `Arc<TranscriptionControl>` a
/// queued `RealtimeBackendWorkItem`'s execution context carries -- otherwise
/// a session-level cancel (transport closed, backend failure, session finish)
/// would never reach a decode a worker already picked up, and it would run to
/// its natural end regardless of the cancel. Builds the work item the exact
/// way `queue_utterance` does (same `backend_control` clone), without needing
/// the full audio-buffering path that method requires.
#[tokio::test]
async fn cancel_backend_jobs_cancels_the_execution_context_shared_by_a_queued_work_item() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    let (result_sender, _result_receiver) = mpsc::channel(4);
    let work_item = RealtimeBackendWorkItem {
        session_key: session.session_id.0.clone(),
        job: backend_job_for_test("cancel-wiring"),
        result_sender,
        cancelled: Arc::clone(&session.backend_cancelled),
        execution_context: Arc::new(openasr_core::RequestExecutionContext::new(
            None,
            Arc::clone(&session.backend_control),
        )),
    };
    assert!(!work_item.execution_context.is_canceled());
    assert!(!work_item.cancelled.load(Ordering::Relaxed));

    session.cancel_backend_jobs();

    assert!(
        work_item.execution_context.is_canceled(),
        "session cancel must flip the control the work item's context shares"
    );
    assert!(work_item.cancelled.load(Ordering::Relaxed));
}

/// A realtime backend job that is already canceled by the time its
/// `spawn_blocking` decode closure runs must exit at its first cooperative
/// checkpoint (the shared greedy driver's pre-step check) instead of running
/// the encoder+decoder to completion, and the model-capacity permit
/// `run_admitted_native_transcription` held for the decode must already be
/// free by the time the result is observable -- proving a canceled realtime
/// job can never pin a model slot for its natural decode duration. Cancels
/// before dispatch (rather than racing a real mid-decode disconnect) so the
/// test is deterministic: the causal chain exercised (permit acquired ->
/// decode runs -> cancellation observed -> decode exits -> permit released)
/// is the same one a live disconnect after permit acquisition would hit.
#[tokio::test]
async fn realtime_backend_job_canceled_before_dispatch_releases_capacity_promptly() {
    // GGML_METAL_DEVICES=0 keeps this test's process from ever registering a
    // Metal device. `resolve_execution_route_for_target` (used below via
    // `transcribe_with_runtime`, purely for model-admission bookkeeping --
    // its resolved route never reaches decode dispatch, see
    // `admission_identity_for_route`) unconditionally enumerates every ggml
    // backend device regardless of the request's own execution target, and
    // the *first* such enumeration in a process is what pays ggml's one-time
    // Metal device + shader-library init -- the actual cost behind this
    // test's old wall-clock flakiness, not this test's own (CPU-only, tiny
    // one-layer fixture) decode. Safe to leave latched for the rest of this
    // process: nextest gives every test its own process, so this can never
    // leak into another test.
    let _metal_devices_off = EnvVarGuard::set("GGML_METAL_DEVICES", "0");

    let temp = tempfile::tempdir().unwrap();
    let pack_path = temp.path().join("realtime-cancel-releases-capacity.oasr");
    let spec = openasr_core::testing::TinyGgufFixtureSpec::
        whisper_oasr_v1_graph_ready_for_runtime_fail_closed("whisper-cancel-fixture");
    openasr_core::testing::write_tiny_gguf_runtime_source(&pack_path, &spec)
        .expect("write whisper fixture pack");

    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::new(NonZeroUsize::new(1).unwrap()),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };

    // One second of a real (non-silent) tone rather than jfk.wav: keeps input
    // audio non-trivial without adding meaningful latency -- with the tiny
    // one-layer fixture pack pinned to CPU-only, the mel+encoder pass and the
    // decode loop's first cooperative-cancel checkpoint both run in low
    // single-digit milliseconds, so clip length is not what makes this test
    // fast.
    let samples: Vec<i16> = (0..16_000)
        .map(|index| {
            let t = index as f32 / 16_000.0;
            ((t * 440.0 * std::f32::consts::TAU).sin() * 4000.0) as i16
        })
        .collect();
    let mut temp_wav = tempfile::Builder::new().suffix(".wav").tempfile().unwrap();
    write_pcm16_mono_16khz_wav(temp_wav.as_file_mut(), &samples).unwrap();
    temp_wav.as_file_mut().flush().unwrap();

    let job = BackendJob {
        utterance_id: TranscriptUtteranceId("utt_cancel".to_string()),
        start_ms: 0,
        end_ms: 1_000,
        segment_id: TranscriptSegmentId("seg_cancel".to_string()),
        model_id: "whisper-cancel-fixture".to_string(),
        language: None,
        task: None,
        prompt: None,
        phrase_bias: None,
        inference_threads: None,
        // Explicit CPU target for the decode dispatch itself, on top of the
        // `_metal_devices_off` guard above (which keeps Metal out of the
        // admission-route enumeration): belt-and-suspenders so this test
        // never depends on GPU/CPU auto-selection.
        execution_target: Some(openasr_core::ExecutionTarget::Cpu),
        word_timestamps: false,
        punctuate: true,
        display_name: "realtime-cancel-test.wav".to_string(),
        temp_wav,
    };

    let execution_context = Arc::new(openasr_core::RequestExecutionContext::new(
        Some("realtime-cancel-test".to_string()),
        Arc::new(openasr_core::TranscriptionControl::new()),
    ));
    execution_context.control.request_cancel();

    let (result_sender, mut result_receiver) = mpsc::channel(1);
    let (worker_sender, _worker_receiver) = mpsc::channel(1);
    let work_item = RealtimeBackendWorkItem {
        session_key: "realtime-cancel-test-session".to_string(),
        job,
        result_sender,
        cancelled: Arc::new(AtomicBool::new(false)),
        execution_context,
    };

    launch_realtime_backend_work_item(runtime.clone(), worker_sender, work_item);

    let result = tokio::time::timeout(Duration::from_secs(2), result_receiver.recv())
        .await
        .expect("canceled realtime job must exit well before a real decode would finish")
        .expect("result channel must receive exactly one result");

    match &result {
        BackendResult::Error(error) => {
            assert!(
                error.to_string().contains("cancel")
                    || error.to_string().to_ascii_lowercase().contains("canceled"),
                "canceled job must fail with a cancellation-shaped error, got: {error}"
            );
        }
        BackendResult::Final(success) => {
            panic!(
                "a job canceled before dispatch must not produce a final transcript: {:?}",
                success.text
            );
        }
    }

    // The permit `run_admitted_native_transcription` held for the decode is
    // released before `transcribe_with_runtime`'s future resolves, which is
    // strictly before this result became observable above -- so this must
    // already succeed, not merely "eventually".
    assert!(
        runtime
            .acquire_native_execution("test-content", None)
            .is_ok(),
        "the model-capacity permit must already be free once the canceled job's result is observed"
    );
}

fn started_controller(session_id: &str, model_id: &str) -> RealtimeSessionController {
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        session_id,
        model_id,
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    controller
}

struct TestServerNativeSession {
    session_id: String,
    next_seq: u64,
    terminal_events_on_finish: bool,
}

impl TestServerNativeSession {
    fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            next_seq: 1,
            terminal_events_on_finish: false,
        }
    }

    fn with_terminal_events(session_id: impl Into<String>) -> Self {
        let mut session = Self::new(session_id);
        session.terminal_events_on_finish = true;
        session
    }

    fn transcript(&mut self, event: RealtimeTranscriptEvent) -> Vec<RealtimeEventEnvelope> {
        self.envelope(RealtimeEvent::Transcript(event))
    }

    fn envelope(&mut self, event: RealtimeEvent) -> Vec<RealtimeEventEnvelope> {
        let envelope = RealtimeEventEnvelope {
            event_type: event.event_type(),
            session_id: RealtimeSessionId(self.session_id.clone()),
            event_id: openasr_core::RealtimeEventId(format!("evt_{:06}", self.next_seq)),
            seq: self.next_seq,
            created_at: timestamp_now(),
            trace_id: None,
            request_id: None,
            event,
        };
        self.next_seq += 1;
        vec![envelope]
    }
}

impl NativeAsrSession for TestServerNativeSession {
    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(self.transcript(RealtimeTranscriptEvent::Partial(
            openasr_core::RealtimeTranscriptPartial {
                utterance_id: TranscriptUtteranceId("utt_native_000001".to_string()),
                segment_id: TranscriptSegmentId("seg_native_000001".to_string()),
                revision: frame.seq,
                text: "native partial".to_string(),
                start_ms: frame.start_ms,
                end_ms: frame.end_ms(),
                is_final: false,
                words: Vec::new(),
                language: None,
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
            },
        )))
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        let mut events = self.transcript(RealtimeTranscriptEvent::Final(
            openasr_core::RealtimeTranscriptFinal {
                utterance_id: TranscriptUtteranceId("utt_native_000001".to_string()),
                segment_id: TranscriptSegmentId("seg_native_000001".to_string()),
                revision: 1,
                text: "native final".to_string(),
                start_ms: 0,
                end_ms: 20,
                is_final: true,
                words: Vec::new(),
                language: None,
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
            },
        ));
        if self.terminal_events_on_finish {
            events.extend(self.envelope(RealtimeEvent::AudioInput(
                RealtimeAudioInputEvent::Stopped(
                    openasr_core::realtime::events::AudioInputStoppedEvent {
                        reason: "client_closed".into(),
                    },
                ),
            )));
            events.extend(self.envelope(RealtimeEvent::Lifecycle(
                RealtimeLifecycleEvent::SessionClosed(
                    openasr_core::realtime::events::SessionClosedEvent {
                        reason: "client_closed".into(),
                    },
                ),
            )));
        }
        Ok(events)
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }
}

/// Warmable native session used only by protocol/lifecycle tests whose fixture
/// pack is metadata-only. Runtime-readiness tests must use executable tensor
/// fixtures and never install this factory.
struct ReadyLifecycleNativeSession {
    inner: TestServerNativeSession,
    startup_events: Option<Vec<RealtimeEventEnvelope>>,
}

impl NativeAsrSession for ReadyLifecycleNativeSession {
    fn session_id(&self) -> &str {
        self.inner.session_id()
    }

    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.push_audio(frame)
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(self.startup_events.take().unwrap_or_default())
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.finish()
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.cancel()
    }
}

/// Deterministic warm-up gate for the full `session.start` readiness test. The
/// wrapped session still owns the normal lifecycle events; only `warm_up` is
/// held until the test explicitly releases it.
struct GatedWarmNativeSession {
    inner: Box<dyn NativeAsrSession>,
    warm_started: std::sync::mpsc::Sender<()>,
    warm_release: Arc<Mutex<std::sync::mpsc::Receiver<()>>>,
}

impl NativeAsrSession for GatedWarmNativeSession {
    fn session_id(&self) -> &str {
        self.inner.session_id()
    }

    fn warm_up(&mut self) -> Result<(), openasr_core::NativeAsrError> {
        self.warm_started.send(()).map_err(|error| {
            openasr_core::NativeAsrError::SessionFailed {
                message: format!("test warm-start signal failed: {error}"),
            }
        })?;
        self.warm_release
            .lock()
            .map_err(|_| openasr_core::NativeAsrError::SessionFailed {
                message: "test warm-release lock is poisoned".to_string(),
            })?
            .recv()
            .map_err(|error| openasr_core::NativeAsrError::SessionFailed {
                message: format!("test warm-release signal failed: {error}"),
            })?;
        Ok(())
    }

    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.push_audio(frame)
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.poll_events()
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.finish()
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.cancel()
    }
}

fn ready_native_lifecycle_session_factory(
    session_id: RealtimeSessionId,
    model_id: impl Into<String>,
    partial_results: bool,
    word_timestamps: bool,
    diarize: bool,
) -> NativeStreamingSessionFactory {
    let model_id = model_id.into();
    Arc::new(move || {
        let mut config =
            RealtimeSessionConfig::new(session_id.0.clone(), model_id.clone(), timestamp_now());
        config.partial_results = partial_results;
        config.word_timestamps = word_timestamps;
        config.diarize = diarize;
        let mut controller = RealtimeSessionController::new(config).map_err(|error| {
            openasr_core::NativeAsrError::SessionFailed {
                message: format!("test lifecycle controller failed: {error}"),
            }
        })?;
        let created = controller.session_created_event(timestamp_now());
        let configured = controller
            .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
            .map_err(|error| openasr_core::NativeAsrError::SessionFailed {
                message: format!("test lifecycle configure failed: {error}"),
            })?;
        let started = controller
            .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
            .map_err(|error| openasr_core::NativeAsrError::SessionFailed {
                message: format!("test lifecycle start failed: {error}"),
            })?;
        Ok(Box::new(ReadyLifecycleNativeSession {
            inner: TestServerNativeSession::new(session_id.0.clone()),
            startup_events: Some(vec![created, configured, started]),
        }) as Box<dyn NativeAsrSession>)
    })
}

/// Native streaming stub whose `push_audio` can hang past the decode watchdog
/// or fail, to exercise the A2 worker failure paths the real packs can't.
enum StubDecodeBehavior {
    Hang(Duration),
    Fail,
    Panic,
}

struct ConfigurableNativeSession {
    session_id: String,
    behavior: StubDecodeBehavior,
}

impl NativeAsrSession for ConfigurableNativeSession {
    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn push_audio(
        &mut self,
        _frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        // Runs on the worker thread, so a real sleep here does not block tokio.
        match &self.behavior {
            StubDecodeBehavior::Hang(duration) => {
                std::thread::sleep(*duration);
                Ok(Vec::new())
            }
            StubDecodeBehavior::Fail => Err(openasr_core::NativeAsrError::SessionFailed {
                message: "stub decode failure".to_string(),
            }),
            // Panic on the worker thread: it unwinds and drops the outcome
            // sender, so the WS task's recv() yields None (worker-died path).
            StubDecodeBehavior::Panic => panic!("stub decode panic"),
        }
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }
}

// A worker advertises that it reached the blocking operation and cannot
// complete until the test permits it. Dropping the control also unblocks it.
struct WorkerGate {
    entered: tokio::sync::oneshot::Sender<()>,
    release: tokio::sync::oneshot::Receiver<()>,
}

struct WorkerGateControl {
    entered: tokio::sync::oneshot::Receiver<()>,
    release: tokio::sync::oneshot::Sender<()>,
}

impl WorkerGate {
    fn new() -> (Self, WorkerGateControl) {
        let (entered, wait_for_entry) = tokio::sync::oneshot::channel();
        let (release, wait_for_release) = tokio::sync::oneshot::channel();
        (
            Self {
                entered,
                release: wait_for_release,
            },
            WorkerGateControl {
                entered: wait_for_entry,
                release,
            },
        )
    }

    fn block(self) {
        let _ = self.entered.send(());
        let _ = self.release.blocking_recv();
    }
}

impl WorkerGateControl {
    async fn wait_for_entry(&mut self) {
        tokio::time::timeout(Duration::from_secs(5), &mut self.entered)
            .await
            .expect("worker must enter the gated operation")
            .expect("worker entered");
    }

    fn release(self) {
        self.release.send(()).expect("worker must still be gated");
    }
}

async fn await_worker_outcome(session: &mut WsSession, expected: NativeStreamingCommandKind) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let worker = session.native_streaming.as_mut().expect("attached worker");
            let outcome = worker.outcomes.recv().await.expect("worker outcome");
            let (kind, events) = session
                .apply_native_streaming_outcome(outcome)
                .await
                .unwrap();
            session
                .forward_native_streaming_events(kind, events)
                .await
                .unwrap();
            if kind == expected {
                break;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("worker did not complete {expected:?}"));
}

struct ControlledPollNativeSession {
    session_id: String,
    poll_gate: Option<WorkerGate>,
    poll_calls: Option<Arc<AtomicUsize>>,
}

impl NativeAsrSession for ControlledPollNativeSession {
    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn push_audio(
        &mut self,
        _frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        if let Some(poll_calls) = &self.poll_calls {
            poll_calls.fetch_add(1, Ordering::AcqRel);
        }
        if let Some(gate) = self.poll_gate.take() {
            gate.block();
        }
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }
}

struct BlockingPushPollNativeSession {
    session_id: String,
    push_gate: Option<WorkerGate>,
    poll_calls: Arc<AtomicUsize>,
}

struct ShutdownNativeSession {
    inner: TestServerNativeSession,
    _resource: Arc<AtomicUsize>,
}

impl Drop for ShutdownNativeSession {
    fn drop(&mut self) {
        // Make premature process teardown deterministic instead of scheduler-dependent.
        std::thread::sleep(Duration::from_millis(50));
    }
}

impl NativeAsrSession for ShutdownNativeSession {
    fn session_id(&self) -> &str {
        self.inner.session_id()
    }
    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.push_audio(frame)
    }
    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.poll_events()
    }
    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.finish()
    }
    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.cancel()
    }
}

impl NativeAsrSession for BlockingPushPollNativeSession {
    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn push_audio(
        &mut self,
        _frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        if let Some(gate) = self.push_gate.take() {
            gate.block();
        }
        Ok(Vec::new())
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.poll_calls.fetch_add(1, Ordering::AcqRel);
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }
}

struct BlockingCancelableNativeSession {
    session_id: String,
    started: std::sync::mpsc::Sender<()>,
    release: Arc<Mutex<std::sync::mpsc::Receiver<()>>>,
}

impl NativeAsrSession for BlockingCancelableNativeSession {
    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn push_audio(
        &mut self,
        _frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.started.send(()).expect("started send");
        self.release
            .lock()
            .expect("release mutex")
            .recv()
            .expect("release blocked push");
        Ok(Vec::new())
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }
}

struct ControlledWarmNativeSession {
    inner: TestServerNativeSession,
    warm_gate: Option<WorkerGate>,
    warm_calls: Arc<AtomicUsize>,
}

struct WarmFailingNativeSession {
    inner: TestServerNativeSession,
}

impl NativeAsrSession for WarmFailingNativeSession {
    fn session_id(&self) -> &str {
        self.inner.session_id()
    }

    fn warm_up(&mut self) -> Result<(), openasr_core::NativeAsrError> {
        Err(openasr_core::NativeAsrError::SessionFailed {
            message: "simulated warm-up allocation failure".to_string(),
        })
    }

    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.push_audio(frame)
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.poll_events()
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.finish()
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.cancel()
    }
}

impl NativeAsrSession for ControlledWarmNativeSession {
    fn session_id(&self) -> &str {
        self.inner.session_id()
    }

    fn warm_up(&mut self) -> Result<(), openasr_core::NativeAsrError> {
        self.warm_calls.fetch_add(1, Ordering::AcqRel);
        if let Some(gate) = self.warm_gate.take() {
            gate.block();
        }
        Ok(())
    }

    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.push_audio(frame)
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.poll_events()
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.finish()
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.cancel()
    }
}

struct MultiFinalizeNativeSession {
    inner: TestServerNativeSession,
    utterance_index: u64,
}

impl MultiFinalizeNativeSession {
    fn utterance_id(&self) -> TranscriptUtteranceId {
        TranscriptUtteranceId(format!("utt_native_{:06}", self.utterance_index))
    }

    fn segment_id(&self) -> TranscriptSegmentId {
        TranscriptSegmentId(format!("seg_native_{:06}", self.utterance_index))
    }
}

impl NativeAsrSession for MultiFinalizeNativeSession {
    fn session_id(&self) -> &str {
        self.inner.session_id()
    }

    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(self.inner.transcript(RealtimeTranscriptEvent::Partial(
            openasr_core::RealtimeTranscriptPartial {
                utterance_id: self.utterance_id(),
                segment_id: self.segment_id(),
                revision: frame.seq,
                text: format!("partial {}", self.utterance_index),
                start_ms: frame.start_ms,
                end_ms: frame.end_ms(),
                is_final: false,
                words: Vec::new(),
                language: None,
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
            },
        )))
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn finalize_utterance(
        &mut self,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        let event = self.inner.transcript(RealtimeTranscriptEvent::Final(
            openasr_core::RealtimeTranscriptFinal {
                utterance_id: self.utterance_id(),
                segment_id: self.segment_id(),
                revision: self.utterance_index.saturating_mul(10),
                text: format!("final {}", self.utterance_index),
                start_ms: 0,
                end_ms: 20,
                is_final: true,
                words: Vec::new(),
                language: None,
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
            },
        ));
        self.utterance_index = self.utterance_index.saturating_add(1);
        Ok(event)
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.finalize_utterance()
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.inner.cancel()
    }
}

struct ThreadRecordingNativeSession {
    session_id: String,
    threads: Arc<Mutex<Vec<std::thread::ThreadId>>>,
}

impl NativeAsrSession for ThreadRecordingNativeSession {
    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn push_audio(
        &mut self,
        _frame: RealtimeAudioFrame,
    ) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        self.threads
            .lock()
            .expect("thread recorder mutex poisoned")
            .push(std::thread::current().id());
        Ok(Vec::new())
    }

    fn poll_events(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn finish(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }

    fn cancel(&mut self) -> Result<Vec<RealtimeEventEnvelope>, openasr_core::NativeAsrError> {
        Ok(Vec::new())
    }
}

fn first_error_code(events: &[RealtimeEventEnvelope]) -> Option<RealtimeErrorCode> {
    events.iter().find_map(|event| match &event.event {
        RealtimeEvent::Error(error) => Some(error.code),
        _ => None,
    })
}

async fn drain_native_until_backend_failed(session: &mut WsSession) {
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let _ = session.drain_native_streaming_outcomes().await;
            if session.backend_failed {
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("native streaming session should fail within timeout");
}

async fn recv_native_event(
    session: &mut WsSession,
    event_receiver: &mut mpsc::Receiver<RealtimeEventEnvelope>,
) -> RealtimeEventEnvelope {
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            session.drain_native_streaming_outcomes().await.unwrap();
            if let Ok(event) = event_receiver.try_recv() {
                return event;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("native streaming session should emit an event within timeout")
}

async fn start_energy_fallback_test_session(
    session: &mut WsSession,
    source_name: &str,
) -> Result<(), ()> {
    let vad = ClientVadConfig {
        engine: Some("energy".to_string()),
        ..Default::default()
    }
    .into_vad_config(DEFAULT_FRAME_DURATION_MS);
    let mut config = RealtimeSessionConfig::new(
        session.session_id.0.clone(),
        "fallback-test-model",
        timestamp_now(),
    );
    config.vad = vad;
    config.buffer = realtime_buffer_config(DEFAULT_FRAME_DURATION_MS, vad).unwrap();
    let mut controller = RealtimeSessionController::new(config).unwrap();
    session.source_name = Some(source_name.to_string());
    session.spawn_backend_worker();
    let created = controller.session_created_event(timestamp_now());
    session.emit_envelope(created).await?;
    let configured = controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    session.emit_envelope(configured).await?;
    let started = controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.emit_envelope(started).await?;
    session.controller = Some(controller);
    Ok(())
}

#[tokio::test]
async fn fallback_first_frame_is_rejected_without_buffering_before_required_stages_are_ready() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    start_energy_fallback_test_session(&mut session, "readiness-fallback")
        .await
        .expect("construct fallback fixture");
    let _ = collect_events(&mut event_receiver).await;
    session.required_stage_readiness = RequiredStageReadinessBarrier::for_session(false);

    let result = session.handle_binary(&vec![0; 640]).await;

    assert!(result.is_err());
    assert!(session.carry.is_empty(), "no pre-ready byte buffering");
    assert_eq!(session.next_frame_seq, 1, "no pre-ready frame admission");
    assert_eq!(session.next_frame_start_ms, 0, "no pre-ready clock advance");
    assert!(session.captured_audio_frames.is_empty());
    assert_eq!(session.pending_backend_jobs, 0);
    assert!(matches!(
        session.audio_frame_receiver.try_recv(),
        Err(tokio::sync::mpsc::error::TryRecvError::Empty)
    ));
    let events = collect_events(&mut event_receiver).await;
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::StartupConfigError)
    );
}

#[tokio::test]
async fn native_first_frame_is_rejected_without_buffering_before_required_stages_are_ready() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("readiness-native"),
            Box::new(TestServerNativeSession::new(session.session_id.0.clone())),
        )
        .await
        .expect("attach native fixture");
    session.required_stage_readiness = RequiredStageReadinessBarrier::for_session(false);

    let result = session.handle_native_streaming_binary(&vec![0; 640]).await;

    assert!(result.is_err());
    assert!(session.carry.is_empty(), "no pre-ready byte buffering");
    assert_eq!(session.next_frame_seq, 1, "no pre-ready frame admission");
    assert_eq!(session.next_frame_start_ms, 0, "no pre-ready clock advance");
    assert!(!session.native_had_speech_since_last_poll);
    assert!(session.native_command_watchdogs.is_empty());
    let events = collect_events(&mut event_receiver).await;
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::StartupConfigError)
    );
    if let Some(worker) = session.native_streaming.take() {
        worker.detach_cancel();
    }
}

async fn start_test_session_with_vad(
    session: &mut WsSession,
    source_name: &str,
    vad: VadConfig,
) -> Result<(), ()> {
    let mut config = RealtimeSessionConfig::new(
        session.session_id.0.clone(),
        "native-vad-test-model",
        timestamp_now(),
    );
    config.vad = vad;
    config.buffer = realtime_buffer_config(DEFAULT_FRAME_DURATION_MS, vad).unwrap();
    let mut controller = RealtimeSessionController::new(config).unwrap();
    session.source_name = Some(source_name.to_string());
    let created = controller.session_created_event(timestamp_now());
    session.emit_envelope(created).await?;
    let configured = controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    session.emit_envelope(configured).await?;
    let started = controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.emit_envelope(started).await?;
    session.controller = Some(controller);
    Ok(())
}

#[tokio::test]
async fn native_streaming_decode_error_fails_closed() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("decode-error"),
            Box::new(ConfigurableNativeSession {
                session_id: session.session_id.0.clone(),
                behavior: StubDecodeBehavior::Fail,
            }),
        )
        .await
        .unwrap();

    session.handle_binary(&vec![0; 640]).await.unwrap();
    drain_native_until_backend_failed(&mut session).await;
    assert!(session.backend_failed);

    let mut events = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        events.push(event);
    }
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::BackendCrashed)
    );
}

#[tokio::test]
async fn native_streaming_decode_timeout_fails_closed() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    // Watchdog far below the stub's hang so the round-trip times out.
    session.native_decode_timeout_override = Some(Duration::from_millis(20));
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("decode-timeout"),
            Box::new(ConfigurableNativeSession {
                session_id: session.session_id.0.clone(),
                behavior: StubDecodeBehavior::Hang(Duration::from_secs(30)),
            }),
        )
        .await
        .unwrap();

    session.handle_binary(&vec![0; 640]).await.unwrap();
    drain_native_until_backend_failed(&mut session).await;
    assert!(session.backend_failed);

    let mut events = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        events.push(event);
    }
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::BackendCrashed)
    );
}

#[tokio::test]
async fn native_streaming_decode_worker_death_fails_closed() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    // The worker thread panics mid-decode: it unwinds and drops the outcome
    // sender, so the WS task observes the worker-died (recv == None) path.
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("worker-death"),
            Box::new(ConfigurableNativeSession {
                session_id: session.session_id.0.clone(),
                behavior: StubDecodeBehavior::Panic,
            }),
        )
        .await
        .unwrap();

    session.handle_binary(&vec![0; 640]).await.unwrap();
    drain_native_until_backend_failed(&mut session).await;
    assert!(session.backend_failed);

    let mut events = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        events.push(event);
    }
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::BackendCrashed)
    );
}

#[tokio::test]
async fn native_streaming_cancel_on_transport_close_detaches_worker() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("transport-close"),
            Box::new(TestServerNativeSession::new(session.session_id.0.clone())),
        )
        .await
        .unwrap();

    // transport_closed detaches the blocked-capable worker and drops the
    // session-local handle without waiting for a terminal decode outcome.
    session
        .finish_native_streaming_session(false, true)
        .await
        .unwrap();

    assert!(session.native_streaming.is_none());
    assert!(session.closed);
    assert!(
        collect_events(&mut event_receiver)
            .await
            .iter()
            .all(|event| event.event_type != "history.recorded")
    );
}

#[tokio::test]
async fn native_streaming_cancel_emits_closed_without_waiting_for_blocked_decode() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session.controller = Some(started_controller(
        &session.session_id.0,
        "whisper-large-v3-turbo",
    ));
    let (started_sender, started_receiver) = std::sync::mpsc::channel();
    let (release_sender, release_receiver) = std::sync::mpsc::channel();
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("cancel-blocked-decode"),
            Box::new(BlockingCancelableNativeSession {
                session_id: session.session_id.0.clone(),
                started: started_sender,
                release: Arc::new(Mutex::new(release_receiver)),
            }),
        )
        .await
        .unwrap();
    session
        .send_native_streaming_command(NativeStreamingCommand::PushAudio(frame(1, 0, 1)))
        .await
        .unwrap();
    started_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("blocked decode started");

    let started_at = Instant::now();
    assert!(session.cancel("client_cancelled").await.is_err());
    assert!(
        started_at.elapsed() < Duration::from_millis(200),
        "cancel waited for the blocked decode"
    );
    assert!(session.native_streaming.is_none());
    assert!(session.closed);
    let events = collect_events(&mut event_receiver).await;
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::Cancelled)
    );
    assert!(
        events
            .iter()
            .any(|event| event.event_type == "session.closed")
    );
    assert!(
        events
            .iter()
            .all(|event| event.event_type != "history.recorded")
    );

    release_sender.send(()).expect("release blocked decode");
}

#[tokio::test]
async fn native_streaming_worker_reuses_thread_across_sessions_with_same_key() {
    let key = test_native_streaming_worker_key("reuse-thread");
    let threads = Arc::new(Mutex::new(Vec::new()));

    for _ in 0..2 {
        let (event_sender, _event_receiver) = mpsc::channel(8);
        let mut session =
            WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
        session
            .attach_native_streaming_session(
                key.clone(),
                Box::new(ThreadRecordingNativeSession {
                    session_id: session.session_id.0.clone(),
                    threads: threads.clone(),
                }),
            )
            .await
            .unwrap();

        session.handle_binary(&vec![0; 640]).await.unwrap();
        session
            .finish_native_streaming_session(true, false)
            .await
            .unwrap();
        assert!(session.native_streaming.is_none());
    }

    let threads = threads.lock().expect("thread recorder mutex poisoned");
    assert_eq!(threads.len(), 2);
    assert_eq!(threads[0], threads[1]);
}

#[test]
fn native_streaming_worker_prune_releases_only_idle_entries() {
    let key = test_native_streaming_worker_key("hard-release");
    let handle = native_streaming_worker_for_key(key.clone());
    let far_future = Instant::now() + Duration::from_secs(120);

    let _ = prune_idle_native_streaming_workers(far_future, Duration::from_secs(60));
    {
        let registry = SHARED_NATIVE_STREAMING_WORKERS
            .get()
            .expect("native streaming worker registry should be initialized");
        let workers = registry
            .lock()
            .expect("native streaming worker registry mutex poisoned");
        assert!(
            workers.contains_key(&key),
            "active native streaming worker must not be pruned"
        );
    }

    handle.state.release();
    drop(handle);
    let removed = prune_idle_native_streaming_workers(far_future, Duration::from_secs(60));
    assert!(removed >= 1);
    let registry = SHARED_NATIVE_STREAMING_WORKERS
        .get()
        .expect("native streaming worker registry should be initialized");
    let workers = registry
        .lock()
        .expect("native streaming worker registry mutex poisoned");
    assert!(
        !workers.contains_key(&key),
        "idle native streaming worker should be pruned after the release threshold"
    );
}

#[tokio::test]
async fn admitted_workers_wait_for_shared_execution_but_not_sibling_lifetimes() {
    let supervisor = NativeExecutionSupervisor::new(NonZeroUsize::new(2).unwrap());
    let execution_gate = supervisor.realtime_execution_gate();
    let occupied = execution_gate.enter(|| false).unwrap();
    let mut sessions = Vec::new();
    for index in 0..2 {
        let (events, _receiver) = mpsc::channel(16);
        let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), events);
        session.native_streaming = Some(
            NativeStreamingDecodeWorker::attach_admitted(
                test_native_streaming_worker_key("shared-operation-gate"),
                Box::new(TestServerNativeSession::new(format!("track-{index}"))),
                Some(supervisor.try_acquire("shared-operation-model").unwrap()),
            )
            .await
            .unwrap(),
        );
        sessions.push(session);
    }
    let (first, second) = sessions.split_at_mut(1);
    let mut first_warm = Box::pin(first[0].native_streaming_command(NativeStreamingCommand::Warm));
    let mut second_warm =
        Box::pin(second[0].native_streaming_command(NativeStreamingCommand::Warm));
    assert!(
        tokio::time::timeout(Duration::from_millis(20), &mut first_warm)
            .await
            .is_err()
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(20), &mut second_warm)
            .await
            .is_err()
    );
    drop(occupied);
    tokio::time::timeout(Duration::from_secs(2), first_warm)
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), second_warm)
        .await
        .unwrap()
        .unwrap();
    assert!(supervisor.try_acquire("shared-operation-model").is_err());
    for mut session in sessions {
        session.native_streaming.take().unwrap().detach_cancel();
    }
    tokio::time::timeout(Duration::from_secs(2), async {
        while supervisor.has_active_sessions() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("ending both streams must release both session permits");
}

#[tokio::test]
async fn admitted_realtime_slots_warm_without_waiting_for_a_sibling_to_close() {
    let supervisor = NativeExecutionSupervisor::new(NonZeroUsize::new(2).unwrap());
    let key = test_native_streaming_worker_key("parallel-admitted-slots");
    let mut sessions = Vec::new();
    for _ in 0..2 {
        let (events, _receiver) = mpsc::channel(16);
        let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), events);
        let permit = supervisor.try_acquire("parallel-admitted-model").unwrap();
        let worker = NativeStreamingDecodeWorker::attach_admitted(
            key.clone(),
            Box::new(TestServerNativeSession::new(session.session_id.0.clone())),
            Some(permit),
        )
        .await
        .unwrap();
        session.native_streaming = Some(worker);
        sessions.push(session);
    }
    let first = tokio::time::timeout(
        Duration::from_secs(2),
        sessions[0].native_streaming_command(NativeStreamingCommand::Warm),
    )
    .await;
    let second = tokio::time::timeout(
        Duration::from_secs(2),
        sessions[1].native_streaming_command(NativeStreamingCommand::Warm),
    )
    .await;
    assert!(supervisor.try_acquire("parallel-admitted-model").is_err());
    if first.as_ref().is_ok_and(|result| result.is_ok())
        && second.as_ref().is_ok_and(|result| result.is_ok())
    {
        let retired = sessions[1].native_streaming.take().unwrap();
        let original_worker = Arc::clone(&retired.state);
        retired.detach_cancel();
        let replacement_permit = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Ok(permit) = supervisor.try_acquire("parallel-admitted-model") {
                    break permit;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("retired slot must release its permit");
        assert_eq!(replacement_permit.slot_index(), 1);
        let replacement = NativeStreamingDecodeWorker::attach_admitted(
            key,
            Box::new(TestServerNativeSession::new(
                sessions[1].session_id.0.clone(),
            )),
            Some(replacement_permit),
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&original_worker, &replacement.state));
        sessions[1].native_streaming = Some(replacement);
        for session in &mut sessions {
            tokio::time::timeout(
                Duration::from_secs(2),
                session.native_streaming_command(NativeStreamingCommand::Warm),
            )
            .await
            .expect("retiring one slot must not block its sibling")
            .unwrap();
        }
        assert!(supervisor.try_acquire("parallel-admitted-model").is_err());
    }
    for mut session in sessions {
        if let Some(worker) = session.native_streaming.take() {
            worker.detach_cancel();
        }
    }
    assert!(first.is_ok_and(|result| result.is_ok()));
    assert!(
        second.is_ok_and(|result| result.is_ok()),
        "an admitted stream waited for its sibling's entire lifetime"
    );
}

// --- Worker watchdog (A.1) and same-key preemption (B) ---
//
// These exercise the structural fix for the "warm-up queues behind a stuck
// worker / a hung decode never returns / idle_unload is pinned for minutes"
// three-symptom bug: a shared native-streaming decode worker OS thread cannot
// be interrupted mid-decode (a stuck Metal `waitUntilCompleted` cannot be
// aborted from another thread), so recovery is eviction -- abandoning the
// worker instance (registry entry + activity accounting), never joining or
// cancelling the stuck thread itself.

#[tokio::test]
async fn native_streaming_watchdog_abandons_stuck_worker_and_frees_new_attach() {
    // Delta-based against the real process-wide singleton, deterministic
    // under `cargo nextest`'s per-test process isolation (the project's
    // mandated test runner) -- see `failed_native_streaming_attach_send_\
    // retires_the_activity_guard`'s identical caveat.
    let before_active = crate::idle_activity::native_activity_active_count();
    let key = test_native_streaming_worker_key("watchdog-abandon");

    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut stuck_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    // Far below the stub's hang so the round-trip times out quickly; this is
    // the same override mechanism the pre-existing
    // `native_streaming_decode_timeout_fails_closed` test uses, now
    // renamed/repurposed as the test escape hatch for the per-kind production
    // budgets (see `native_streaming_command_timeout`).
    stuck_session.native_decode_timeout_override = Some(Duration::from_millis(20));
    stuck_session
        .attach_native_streaming_session(
            key.clone(),
            Box::new(ConfigurableNativeSession {
                session_id: stuck_session.session_id.0.clone(),
                behavior: StubDecodeBehavior::Hang(Duration::from_secs(30)),
            }),
        )
        .await
        .unwrap();
    assert_eq!(
        crate::idle_activity::native_activity_active_count(),
        before_active + 1,
        "attach must enter the process-wide activity count"
    );

    // Sends PushAudio, which the stub hangs on for 30s -- far longer than
    // this test should ever wait.
    stuck_session.handle_binary(&vec![0; 640]).await.unwrap();
    drain_native_until_backend_failed(&mut stuck_session).await;
    assert!(stuck_session.backend_failed);
    let mut events = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        events.push(event);
    }
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::BackendCrashed)
    );

    // The watchdog fired: this attach's activity accounting must be released
    // even though the underlying OS thread is still stuck 30s deep in
    // `push_audio`'s sleep, and the reaper-visible idle state must recover.
    assert_eq!(
        crate::idle_activity::native_activity_active_count(),
        before_active,
        "the decode watchdog must force-release the stuck attach's activity guard"
    );
    assert!(
        crate::idle_activity::native_activity_is_idle_for(
            Instant::now() + Duration::from_secs(3600),
            Duration::from_secs(1)
        ),
        "idle_unload's reaper-visible idle state must recover once the stuck \
         attach's guard is released, not stay pinned for as long as the \
         abandoned thread takes to (maybe never) unwind"
    );

    // A brand new attach for the SAME key must get a fresh worker right away
    // -- not queue behind the still-stuck OS thread.
    let (event_sender2, mut event_receiver2) = mpsc::channel(8);
    let mut fresh_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender2);
    let attach_started = Instant::now();
    fresh_session
        .attach_native_streaming_session(
            key,
            Box::new(TestServerNativeSession::new(
                fresh_session.session_id.0.clone(),
            )),
        )
        .await
        .unwrap();
    assert!(
        attach_started.elapsed() < Duration::from_millis(500),
        "attach after an abandoned worker must not queue behind the stuck OS thread"
    );

    fresh_session.handle_binary(&vec![0; 640]).await.unwrap();
    let event = recv_native_event(&mut fresh_session, &mut event_receiver2).await;
    assert_eq!(event.event_type, "transcript.partial");
    fresh_session
        .finish_native_streaming_session(true, false)
        .await
        .unwrap();
}

#[tokio::test]
async fn native_streaming_same_key_preemption_frees_new_attach_after_client_disconnect() {
    let key = test_native_streaming_worker_key("same-key-preemption");
    let threads = Arc::new(Mutex::new(Vec::new()));

    let runtime = ServerRuntime::default();
    runtime
        .native_execution
        .remote_policy()
        .set_reconnect_grace(Duration::from_millis(20));
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut abandoned_session = WsSession::new(runtime.clone(), test_distribution(), event_sender);
    let (started_sender, started_receiver) = std::sync::mpsc::channel();
    let (release_sender, release_receiver) = std::sync::mpsc::channel();
    abandoned_session
        .attach_native_streaming_session(
            key.clone(),
            Box::new(BlockingCancelableNativeSession {
                session_id: abandoned_session.session_id.0.clone(),
                started: started_sender,
                release: Arc::new(Mutex::new(release_receiver)),
            }),
        )
        .await
        .unwrap();
    abandoned_session
        .send_native_streaming_command(NativeStreamingCommand::PushAudio(frame(1, 0, 1)))
        .await
        .unwrap();
    started_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("blocked decode started");

    // Client disconnects: the existing transport-close path already calls
    // `detach_cancel` (sets `cancel_requested`, drops the per-session command
    // channel) -- no new protocol -- but the worker OS thread is still stuck
    // inside the blocked `push_audio` call above and cannot act on either
    // signal yet.
    abandoned_session
        .finish_native_streaming_session(false, true)
        .await
        .unwrap();
    assert!(abandoned_session.native_streaming.is_none());
    tokio::time::sleep(Duration::from_millis(50)).await;

    // After the reconnect window the held occupant is canceled. A brand new
    // attach for the same key must not queue behind the still-blocked worker:
    // `native_streaming_worker_for_key` must observe the disconnected occupant
    // and preempt it immediately.
    let (event_sender2, _event_receiver2) = mpsc::channel(8);
    let mut fresh_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender2);
    let attach_started = Instant::now();
    fresh_session
        .attach_native_streaming_session(
            key,
            Box::new(ThreadRecordingNativeSession {
                session_id: fresh_session.session_id.0.clone(),
                threads: threads.clone(),
            }),
        )
        .await
        .unwrap();
    fresh_session
        .send_native_streaming_command(NativeStreamingCommand::PushAudio(frame(1, 0, 1)))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            fresh_session
                .drain_native_streaming_outcomes()
                .await
                .unwrap();
            if !threads
                .lock()
                .expect("thread recorder mutex poisoned")
                .is_empty()
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect(
        "the fresh attach must make progress promptly on a new worker, not \
         queue behind the disconnected session's still-blocked one",
    );
    assert!(
        attach_started.elapsed() < Duration::from_millis(500),
        "same-key preemption must not wait for the abandoned worker"
    );

    fresh_session
        .finish_native_streaming_session(true, false)
        .await
        .unwrap();

    // Let the old, preempted worker's blocked decode return, so it does not
    // sit blocked in the background for the rest of this test binary's life.
    release_sender.send(()).expect("release blocked decode");
}

#[tokio::test]
async fn watchdog_abandon_reclaims_admission_permit_and_late_return_does_not_double_release() {
    // The decode watchdog must reclaim a wedged worker's model-capacity permit
    // when it abandons it -- otherwise a decode stuck in an uninterruptible
    // Metal call (which never drops the worker thread's permit) leaks the
    // admission slot, and every later attach for the same identity is rejected
    // at limit-1 until the daemon restarts. Reclaiming must also be safe against
    // the wedged thread finally returning long afterwards: the token's
    // single-owner `take_permit` hand-off guarantees the slot is released
    // exactly once, never double-released onto whatever fresh session took over.
    let supervisor = NativeExecutionSupervisor::new(NonZeroUsize::new(1).unwrap());
    let model_identity = "native:test-permit-reclaim@pack".to_string();
    let permit = supervisor
        .try_acquire(model_identity.clone())
        .expect("first attach acquires the single model slot");
    assert!(
        supervisor.try_acquire(model_identity.clone()).is_err(),
        "limit-1 admission must reject a second concurrent session for the same identity"
    );

    let key = test_native_streaming_worker_key("watchdog-permit-reclaim");
    let (started_sender, started_receiver) = std::sync::mpsc::channel();
    let (release_sender, release_receiver) = std::sync::mpsc::channel();
    let worker = NativeStreamingDecodeWorker::attach_admitted(
        key,
        Box::new(BlockingCancelableNativeSession {
            session_id: "watchdog-permit-reclaim".to_string(),
            started: started_sender,
            release: Arc::new(Mutex::new(release_receiver)),
        }),
        Some(permit),
    )
    .await
    .expect("attach must succeed");

    // Drive the worker into a wedged decode that still owns the permit: the stub
    // blocks inside push_audio until released, exactly like a Metal decode that
    // never completes.
    worker
        .commands
        .send(NativeStreamingCommandEnvelope {
            kind: NativeStreamingCommandKind::PushAudio,
            command: NativeStreamingCommand::PushAudio(frame(1, 0, 1)),
        })
        .await
        .expect("worker must accept the command");
    started_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("blocked decode started");
    assert!(
        supervisor.try_acquire(model_identity.clone()).is_err(),
        "a wedged worker must still hold its admission permit"
    );

    // Decode watchdog fires: evict the wedged worker and reclaim its permit,
    // even though the OS thread is still stuck inside push_audio.
    abandon_stuck_native_streaming_worker(&worker.key, &worker.state, "test-permit-reclaim");
    let reclaimed = supervisor
        .try_acquire(model_identity.clone())
        .expect("the watchdog must reclaim the wedged worker's admission permit");
    assert!(
        supervisor.try_acquire(model_identity.clone()).is_err(),
        "the reclaimed slot is now held by the fresh session; admission stays at limit-1"
    );

    // Let the wedged thread finally return, long after the watchdog reclaimed
    // its permit. Dropping the worker closes its channels so the thread exits
    // its loop once push_audio returns; the per-key acquire count dropping to
    // zero is the deterministic signal that the thread ran its late cleanup
    // (which calls `take_permit` again -- and must find `None`).
    let state = worker.state.clone();
    drop(worker);
    release_sender.send(()).expect("release the blocked decode");
    let deadline = Instant::now() + Duration::from_secs(2);
    while state.active_or_attaching.load(Ordering::Acquire) != 0 {
        assert!(
            Instant::now() < deadline,
            "the abandoned worker thread must eventually return after release"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        supervisor.try_acquire(model_identity.clone()).is_err(),
        "a late-returning wedged decode must not double-release the admission slot \
         the fresh session now holds"
    );

    drop(reclaimed);
    assert!(
        supervisor.try_acquire(model_identity).is_ok(),
        "releasing the fresh session's permit frees the single slot exactly once"
    );
}

#[test]
fn abandoned_worker_warm_up_does_not_mark_model_resident() {
    // Regression test for the "late write-back after abandonment" hazard
    // called out by the investigation this closes: a worker instance
    // abandoned by the decode watchdog or same-key preemption can still be
    // stuck deep inside `session.warm_up()` when it is abandoned (the OS
    // thread cannot be interrupted); if that call eventually returns, it must
    // not mark the process-wide model resident on behalf of a worker
    // instance the rest of the process has already forgotten about.
    let _generation_guard = crate::idle_activity::native_unload_generation_test_lock_blocking();
    crate::idle_activity::bump_native_unload_generation();
    let residency_key = crate::idle_activity::NativeRuntimeResidencyKey::legacy_path(
        std::path::Path::new("abandoned-warm-up"),
    );
    assert!(!crate::idle_activity::native_model_is_resident(
        &residency_key
    ));

    let abandoned = AtomicBool::new(true);
    let mut session = TestServerNativeSession::new("abandoned-warm-up");
    warm_up_native_streaming_session_once(&mut session, &abandoned, &residency_key)
        .expect("warm-up itself still succeeds -- only its process-wide side effect is discarded");
    assert!(
        !crate::idle_activity::native_model_is_resident(&residency_key),
        "a warm-up finishing after its worker was abandoned must not mark the model resident"
    );

    // Sanity check that the `abandoned` flag -- not something else -- is
    // what suppressed the mark above: the same call with `abandoned=false`
    // (the normal, not-abandoned path) must still mark resident. Runs on a
    // fresh OS thread so `warm_up_native_streaming_session_once`'s
    // thread-local `WARMED_AT_GENERATION` gate (already warmed at this
    // generation on the current test thread, from the call above) does not
    // skip this one.
    let normal_key = residency_key.clone();
    std::thread::spawn(move || {
        let not_abandoned = AtomicBool::new(false);
        let mut session = TestServerNativeSession::new("normal-warm-up");
        warm_up_native_streaming_session_once(&mut session, &not_abandoned, &normal_key).unwrap();
    })
    .join()
    .unwrap();
    assert!(
        crate::idle_activity::native_model_is_resident(&residency_key),
        "the normal (not abandoned) path must still mark resident"
    );
}

// BLOCKER 1 regression: abandoning the attach that occupies a shared per-key
// worker must not poison a healthy sibling queued behind it on the same OS
// thread. This is the boot-warmup + first-dictation overlap the investigation
// pinned: the old per-worker `abandoned` flag (plus an `attach()`-time occupant
// record that a later queued attach overwrote) let a watchdog fire on the
// occupant, mark the whole worker abandoned, release the wrong guard, and make
// the worker skip the (perfectly healthy) queued sibling on pickup. The
// per-attach `AttachToken` scopes every one of those effects to the single
// attach that actually holds the thread.
#[tokio::test]
async fn watchdog_abandoning_the_occupant_does_not_poison_a_queued_sibling() {
    let before_active = crate::idle_activity::native_activity_active_count();
    let before_abandoned = abandoned_stuck_worker_count();
    let key = test_native_streaming_worker_key("sibling-not-poisoned");

    // Attach A ("boot warmup"): occupies the worker, blocking in `push_audio`
    // until we release it, with a tight watchdog override so its round trip
    // times out in milliseconds instead of the production stuck bound.
    let (event_sender_a, _event_receiver_a) = mpsc::channel(8);
    let mut occupant_session = WsSession::new(
        ServerRuntime::default(),
        test_distribution(),
        event_sender_a,
    );
    occupant_session.native_decode_timeout_override = Some(Duration::from_millis(20));
    let (started_sender, started_receiver) = std::sync::mpsc::channel();
    let (release_sender, release_receiver) = std::sync::mpsc::channel();
    occupant_session
        .attach_native_streaming_session(
            key.clone(),
            Box::new(BlockingCancelableNativeSession {
                session_id: occupant_session.session_id.0.clone(),
                started: started_sender,
                release: Arc::new(Mutex::new(release_receiver)),
            }),
        )
        .await
        .unwrap();

    // Attach B ("first dictation"): same key, so it queues behind A on the
    // exact same worker OS thread. A healthy session that emits a partial per
    // pushed frame.
    let (event_sender_b, mut event_receiver_b) = mpsc::channel(8);
    let mut sibling_session = WsSession::new(
        ServerRuntime::default(),
        test_distribution(),
        event_sender_b,
    );
    sibling_session
        .attach_native_streaming_session(
            key.clone(),
            Box::new(TestServerNativeSession::new(
                sibling_session.session_id.0.clone(),
            )),
        )
        .await
        .unwrap();
    assert_eq!(
        crate::idle_activity::native_activity_active_count(),
        before_active + 2,
        "both the occupant and the queued sibling must count active"
    );

    // B's frame buffers in B's own command channel while A holds the worker.
    sibling_session
        .send_native_streaming_command(NativeStreamingCommand::PushAudio(frame(1, 0, 1)))
        .await
        .unwrap();

    // Drive A into its blocked decode and let A's watchdog fire.
    occupant_session
        .send_native_streaming_command(NativeStreamingCommand::PushAudio(frame(1, 0, 1)))
        .await
        .unwrap();
    started_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("occupant decode started");
    drain_native_until_backend_failed(&mut occupant_session).await;
    assert!(occupant_session.backend_failed);

    // The watchdog abandoned exactly ONE attach (A): A's guard is freed, but
    // B's is untouched, and the fail-loud counter counted this one hang.
    assert_eq!(
        crate::idle_activity::native_activity_active_count(),
        before_active + 1,
        "abandoning the occupant must free ONLY its guard, never the queued sibling's"
    );
    assert_eq!(
        abandoned_stuck_worker_count(),
        before_abandoned + 1,
        "a genuine decode-watchdog abandonment must count toward the fail-loud budget (S1)"
    );

    // The real teardown after a backend failure closes A's command channel
    // (transport-close -> `detach_cancel`), which is what lets the worker OS
    // thread stop serving A and advance to B's queued Attach once A's blocked
    // call returns. Without this the thread would sit forever waiting for A's
    // next command -- the same structural "one attach pins the thread" the fix
    // bounds, not something the abandonment itself resolves.
    occupant_session
        .finish_native_streaming_session(false, true)
        .await
        .unwrap();

    // Release A's blocked decode; the worker finishes A and picks up B's
    // queued Attach. B must decode normally -- not be skipped as "abandoned".
    release_sender.send(()).expect("release occupant decode");
    let event = recv_native_event(&mut sibling_session, &mut event_receiver_b).await;
    assert_eq!(
        event.event_type, "transcript.partial",
        "the queued sibling must run normally after the occupant is abandoned, \
         proving the abandonment did not poison it"
    );

    sibling_session
        .finish_native_streaming_session(true, false)
        .await
        .unwrap();
    assert_eq!(
        crate::idle_activity::native_activity_active_count(),
        before_active,
        "finishing the sibling cleanly returns activity accounting to baseline"
    );
}

// BLOCKER 2 regression: the client-disconnect path must free `idle_unload`
// accounting immediately -- it must not wait on the (large) decode watchdog,
// nor on the worker OS thread returning from a decode it may be permanently
// stuck in. Tokenization is what makes releasing the guard here safe: it is
// scoped to exactly this session's own accounting.
#[tokio::test]
async fn client_disconnect_frees_idle_even_while_decode_thread_is_stuck() {
    let before_active = crate::idle_activity::native_activity_active_count();
    let key = test_native_streaming_worker_key("disconnect-frees-idle");
    let runtime = ServerRuntime::default();
    runtime
        .native_execution
        .remote_policy()
        .set_reconnect_grace(Duration::from_millis(20));

    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(runtime, test_distribution(), event_sender);
    let (started_sender, started_receiver) = std::sync::mpsc::channel();
    let (release_sender, release_receiver) = std::sync::mpsc::channel();
    session
        .attach_native_streaming_session(
            key,
            Box::new(BlockingCancelableNativeSession {
                session_id: session.session_id.0.clone(),
                started: started_sender,
                release: Arc::new(Mutex::new(release_receiver)),
            }),
        )
        .await
        .unwrap();
    session
        .send_native_streaming_command(NativeStreamingCommand::PushAudio(frame(1, 0, 1)))
        .await
        .unwrap();
    started_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("decode started");
    let active_during_decode = crate::idle_activity::native_activity_active_count();
    assert!(
        active_during_decode > before_active,
        "the attach must count active while its decode runs (before={before_active}, during={active_during_decode})"
    );

    // Client disconnects: the session is held for the reconnect window, then
    // expired. Idle accounting must still be retired by detach_cancel on expiry
    // without waiting on the stuck OS thread.
    session
        .finish_native_streaming_session(false, true)
        .await
        .unwrap();
    assert!(session.native_streaming.is_none());
    tokio::time::sleep(Duration::from_millis(50)).await;

    assert!(
        crate::idle_activity::native_activity_active_count() <= before_active,
        "after the reconnect window the held occupant must retire idle accounting \
         without waiting on the worker OS thread still blocked inside the decode"
    );
    assert!(
        crate::idle_activity::native_activity_is_idle_for(
            Instant::now() + Duration::from_secs(3600),
            Duration::from_secs(1)
        ),
        "idle_unload's reaper-visible idle state must recover when the reconnect \
         window expires, not wait out the stuck decode thread"
    );

    // Let the still-blocked worker decode return so it does not sit blocked for
    // the rest of this test binary's life.
    release_sender.send(()).expect("release blocked decode");
}

// S1/S2: the fail-loud abandonment threshold is a pure, documented predicate;
// pin it numerically so a silent drift (e.g. someone bumping the constant)
// cannot go unnoticed. The real `process::exit` is `#[cfg(not(test))]`-gated,
// so this exercises only the decision, never the exit.
#[test]
fn abandonment_fail_loud_threshold_matches_the_documented_budget() {
    assert_eq!(MAX_ABANDONED_STUCK_WORKERS_BEFORE_EXIT, 3);
    assert!(!abandonment_count_requires_fail_loud(0));
    assert!(!abandonment_count_requires_fail_loud(1));
    assert!(!abandonment_count_requires_fail_loud(2));
    assert!(
        abandonment_count_requires_fail_loud(3),
        "the third abandoned (leaked, wedged) worker must trip the fail-loud exit"
    );
    assert!(abandonment_count_requires_fail_loud(4));
}

// S2: the production decode-watchdog budget must be the single 60s stuck bound
// for every command kind (no kind is safely "light" -- each can drive a real
// whole-window or frame-synchronous decode). A numeric assertion guards
// against a silent budget regression back toward the old 3s/6s split that
// would false-kill a legitimate long-utterance decode (BLOCKER 2).
#[test]
fn production_decode_watchdog_budget_is_the_stuck_bound_for_every_command_kind() {
    for kind in [
        NativeStreamingCommandKind::Warm,
        NativeStreamingCommandKind::PushAudio,
        NativeStreamingCommandKind::Poll,
        NativeStreamingCommandKind::Finalize,
        NativeStreamingCommandKind::SplitUtterance,
        NativeStreamingCommandKind::Finish,
        NativeStreamingCommandKind::Cancel,
    ] {
        assert_eq!(
            native_streaming_command_timeout(kind),
            Duration::from_secs(60),
            "command kind {kind:?} must map to the 60s command-agnostic stuck bound"
        );
    }
}

#[test]
fn into_vad_config_hangover_is_mode_conditional() {
    let saved = std::env::var("OPENASR_VAD").ok();
    // SAFETY: only this test (within the openasr-server test binary) mutates
    // OPENASR_VAD; assertions are sequential and the original is restored.
    unsafe { std::env::remove_var("OPENASR_VAD") };

    let neural = ClientVadConfig {
        engine: Some("neural".to_string()),
        ..Default::default()
    }
    .into_vad_config(DEFAULT_FRAME_DURATION_MS);
    assert_eq!(neural.mode, VadMode::ExternalProbability);
    assert_eq!(
        neural.speech_start_ms,
        openasr_core::diarize::vad::DEFAULT_NEURAL_SPEECH_START_MS
    );
    assert_eq!(
        neural.speech_stop_ms,
        openasr_core::diarize::vad::SHORT_NEURAL_SPEECH_STOP_MS
    );
    assert_eq!(neural.pre_roll_ms, VadConfig::default().pre_roll_ms);

    let energy = ClientVadConfig {
        engine: Some("energy".to_string()),
        ..Default::default()
    }
    .into_vad_config(DEFAULT_FRAME_DURATION_MS);
    assert_eq!(energy.mode, VadMode::Energy);
    assert_eq!(energy.speech_start_ms, VadConfig::default().speech_start_ms);
    assert_eq!(energy.speech_stop_ms, VadConfig::default().speech_stop_ms);

    // An explicit client value wins in either mode.
    let pinned = ClientVadConfig {
        engine: Some("neural".to_string()),
        speech_stop_ms: Some(123),
        ..Default::default()
    }
    .into_vad_config(DEFAULT_FRAME_DURATION_MS);
    assert_eq!(pinned.speech_stop_ms, 123);

    match saved {
        Some(value) => unsafe { std::env::set_var("OPENASR_VAD", value) },
        None => unsafe { std::env::remove_var("OPENASR_VAD") },
    }
}

#[test]
fn backend_result_timeout_parses_override_and_falls_back_to_default() {
    assert_eq!(
        parse_backend_result_timeout(None),
        DEFAULT_BACKEND_RESULT_TIMEOUT
    );
    assert_eq!(
        parse_backend_result_timeout(Some("")),
        DEFAULT_BACKEND_RESULT_TIMEOUT
    );
    assert_eq!(
        parse_backend_result_timeout(Some("not-a-number")),
        DEFAULT_BACKEND_RESULT_TIMEOUT
    );
    // 0 is rejected (a zero-length watchdog would fire immediately) -> default.
    assert_eq!(
        parse_backend_result_timeout(Some("0")),
        DEFAULT_BACKEND_RESULT_TIMEOUT
    );
    assert_eq!(
        parse_backend_result_timeout(Some("60")),
        Duration::from_secs(60)
    );
    assert_eq!(
        parse_backend_result_timeout(Some("  120  ")),
        Duration::from_secs(120)
    );
}

#[test]
fn realtime_words_from_transcription_maps_seconds_to_milliseconds() {
    let transcription = Transcription {
        truncated_decodes: Vec::new(),
        unnamed_speakers: Vec::new(),
        text: "hello world".to_string(),
        segments: vec![openasr_core::Segment {
            start: 0.0,
            end: 1.0,
            text: "hello world".to_string(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: vec![
                WordTimestamp {
                    word: "hello".to_string(),
                    start: 0.12,
                    end: 0.345,
                    confidence: None,
                },
                WordTimestamp {
                    word: "world".to_string(),
                    start: 0.345,
                    end: 0.9,
                    confidence: None,
                },
                WordTimestamp {
                    word: "clamped".to_string(),
                    start: 1.0,
                    end: 0.5,
                    confidence: None,
                },
            ],
        }],
        longform: None,
        language: None,
        ..Default::default()
    };

    let words = realtime_words_from_transcription(&transcription);

    assert_eq!(
        words,
        vec![
            RealtimeTranscriptWord {
                word: "hello".to_string(),
                start_ms: 120,
                end_ms: 345,
                confidence: None,
            },
            RealtimeTranscriptWord {
                word: "world".to_string(),
                start_ms: 345,
                end_ms: 900,
                confidence: None,
            },
            RealtimeTranscriptWord {
                word: "clamped".to_string(),
                start_ms: 1000,
                end_ms: 1000,
                confidence: None,
            },
        ]
    );
}

#[test]
fn shared_backend_scheduler_keeps_session_fifo_while_coalescing_sessions() {
    let mut pending_by_session = HashMap::new();
    let mut active_sessions = HashSet::new();
    handle_realtime_backend_worker_message(
        RealtimeBackendWorkerMessage::Job(work_item_for_test("s1", "1a")),
        &mut pending_by_session,
        &mut active_sessions,
    );
    handle_realtime_backend_worker_message(
        RealtimeBackendWorkerMessage::Job(work_item_for_test("s1", "1b")),
        &mut pending_by_session,
        &mut active_sessions,
    );
    handle_realtime_backend_worker_message(
        RealtimeBackendWorkerMessage::Job(work_item_for_test("s2", "2a")),
        &mut pending_by_session,
        &mut active_sessions,
    );

    let mut ready =
        take_ready_realtime_backend_items(&mut pending_by_session, &mut active_sessions);
    ready.sort_by(|left, right| left.session_key.cmp(&right.session_key));
    assert_eq!(ready.len(), 2);
    assert_eq!(ready[0].session_key, "s1");
    assert_eq!(ready[0].job.utterance_id.0, "utt_1a");
    assert_eq!(ready[1].session_key, "s2");
    assert_eq!(ready[1].job.utterance_id.0, "utt_2a");
    assert!(active_sessions.contains("s1"));
    assert!(active_sessions.contains("s2"));
    assert_eq!(
        pending_by_session
            .get("s1")
            .expect("second s1 item remains queued")
            .len(),
        1
    );

    handle_realtime_backend_worker_message(
        RealtimeBackendWorkerMessage::Completed {
            session_key: "s1".to_string(),
        },
        &mut pending_by_session,
        &mut active_sessions,
    );
    let ready = take_ready_realtime_backend_items(&mut pending_by_session, &mut active_sessions);
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].session_key, "s1");
    assert_eq!(ready[0].job.utterance_id.0, "utt_1b");
}

#[test]
fn websocket_writer_uses_explicit_close_frames_by_termination() {
    match ws_close(1000) {
        Message::Close(Some(frame)) => {
            assert_eq!(frame.code, 1000);
            assert_eq!(frame.reason.as_str(), "openasr_session_closed");
        }
        other => panic!("expected explicit close frame, got {other:?}"),
    }
    match ws_close(1011) {
        Message::Close(Some(frame)) => {
            assert_eq!(frame.code, 1011);
            assert_eq!(frame.reason.as_str(), "openasr_session_error");
        }
        other => panic!("expected explicit close frame, got {other:?}"),
    }
    assert_eq!(
        ws_close_code_for_error(RealtimeErrorCode::StartupConfigError),
        1008
    );
    assert_eq!(
        ws_close_code_for_error(RealtimeErrorCode::UnsupportedAudioFormat),
        1003
    );
    assert_eq!(
        ws_close_code_for_error(RealtimeErrorCode::BackendCrashed),
        1011
    );
    assert_eq!(ws_close_code_for_error(RealtimeErrorCode::Cancelled), 1000);
}

#[tokio::test]
async fn unsupported_legacy_stop_and_flush_controls_fail_closed() {
    for message_type in ["audio.input.stop", "transcript.flush"] {
        let (event_sender, mut event_receiver) = mpsc::channel(2);
        let mut session =
            WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
        let message = format!(r#"{{"type":"{message_type}"}}"#);

        assert!(session.handle_text(&message).await.is_err());
        let event = event_receiver
            .try_recv()
            .expect("unsupported control emits an error");
        assert_eq!(event.event_type, "error");
        match event.event {
            RealtimeEvent::Error(RealtimeErrorEvent {
                code: RealtimeErrorCode::StartupConfigError,
                message,
                recoverable: false,
            }) => {
                assert!(message.contains("Unsupported realtime control message schema"));
                assert!(message.contains(message_type));
            }
            other => panic!("expected startup_config_error event, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn session_start_rejects_removed_translation_and_unknown_configuration_fields() {
    let _openasr_device = isolate_openasr_device();
    for unknown_field in [
        r#""translation":{"target_language":"en"}"#,
        r#""future_session_option":true"#,
    ] {
        let (event_sender, mut event_receiver) = mpsc::channel(2);
        let mut session =
            WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
        let message = format!(
            r#"{{"type":"session.start","session":{{"model":"whisper-large-v3-turbo",{unknown_field}}}}}"#
        );

        assert!(session.handle_text(&message).await.is_err());
        let event = event_receiver
            .try_recv()
            .expect("invalid session.start configuration emits an error");
        assert_eq!(event.event_type, "error");
        match event.event {
            RealtimeEvent::Error(RealtimeErrorEvent {
                code: RealtimeErrorCode::StartupConfigError,
                message,
                recoverable: false,
            }) => {
                assert!(message.contains("Unsupported realtime control message schema"));
                let field_name = unknown_field
                    .split_once(':')
                    .expect("test field contains a colon")
                    .0
                    .trim_matches('"');
                assert!(message.contains(&format!("unknown field `{field_name}`")));
            }
            other => panic!("expected startup_config_error event, got {other:?}"),
        }
    }
}

#[test]
fn session_start_keeps_unknown_envelope_fields_extensible() {
    let message = serde_json::json!({
        "type": "session.start",
        "future_envelope_field": { "version": 2 },
        "session": { "model": "whisper-large-v3-turbo" }
    });

    let parsed = serde_json::from_value::<ClientMessage>(message);
    assert!(
        parsed.is_ok(),
        "only the nested session.start configuration is fail-closed: {parsed:?}"
    );
}

#[test]
fn fuzz_parse_client_message_rejects_invalid_json_and_accepts_session_close() {
    assert!(fuzz_parse_client_message(b"not-json").is_err());
    assert!(fuzz_parse_client_message(br#"{"type":"session.close"}"#).is_ok());
}

#[test]
fn protocol_event_id_uses_zero_padded_proto_sequence() {
    assert_eq!(protocol_event_id(1), "proto_000001");
    assert_eq!(protocol_event_id(42), "proto_000042");
}

async fn rendered_sse_event(event: Event) -> String {
    use axum::response::IntoResponse;
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(1);
    sender.send(Ok(event)).await.unwrap();
    drop(sender);
    let response = Sse::new(ReceiverStream::new(receiver)).into_response();
    let bytes = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn send_sse_emits_named_session_envelope() {
    let (sender, mut receiver) = mpsc::channel(1);
    let envelope = one_shot_controller("whisper-large-v3-turbo")
        .session_created_event("2026-09-07T00:00:00.000Z");
    let event_id = envelope.event_id.0.clone();
    send_sse(&sender, envelope).await;
    let event = tokio::time::timeout(std::time::Duration::from_millis(200), receiver.recv())
        .await
        .expect("send_sse must enqueue an SSE frame")
        .expect("channel open")
        .expect("event");
    let body = rendered_sse_event(event).await;
    assert!(body.contains("event: session.created"), "{body}");
    assert!(body.contains(&format!("id: {event_id}")), "{body}");
    assert!(body.contains("\"type\":\"session.created\""), "{body}");
}

#[tokio::test]
async fn send_event_delivers_the_envelope_or_fails_closed() {
    let envelope = one_shot_controller("whisper-large-v3-turbo")
        .session_created_event("2026-09-07T00:00:00.000Z");
    let (sender, mut receiver) = mpsc::channel(1);
    assert_eq!(send_event(&sender, envelope.clone()).await, Ok(()));
    let got = tokio::time::timeout(std::time::Duration::from_millis(200), receiver.recv())
        .await
        .expect("send_event must deliver without hanging")
        .expect("envelope");
    assert_eq!(got.event_type, "session.created");
    assert_eq!(got.event_id, envelope.event_id);

    let (closed_sender, closed_receiver) = mpsc::channel(1);
    drop(closed_receiver);
    assert_eq!(send_event(&closed_sender, envelope).await, Err(()));
}

#[tokio::test]
async fn native_streaming_session_receives_binary_frames_without_file_fallback_worker() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("binary-frames"),
            Box::new(TestServerNativeSession::new(session.session_id.0.clone())),
        )
        .await
        .unwrap();

    session.handle_binary(&vec![0; 640]).await.unwrap();

    assert!(session.controller.is_none());
    assert!(session.backend_jobs.is_none());
    assert_eq!(session.pending_backend_jobs, 0);
    let event = recv_native_event(&mut session, &mut event_receiver).await;
    assert_eq!(event.event_type, "transcript.partial");
    match event.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(partial)) => {
            assert_eq!(partial.text, "native partial");
            assert_eq!(partial.start_ms, 0);
            assert_eq!(partial.end_ms, 20);
        }
        other => panic!("expected transcript.partial, got {other:?}"),
    }
}

#[tokio::test]
async fn native_streaming_slow_poll_does_not_block_audio_ingest() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let (gate, mut control) = WorkerGate::new();
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("slow-poll-ingest"),
            Box::new(ControlledPollNativeSession {
                session_id: session.session_id.0.clone(),
                poll_gate: Some(gate),
                poll_calls: None,
            }),
        )
        .await
        .unwrap();

    session.native_had_speech_since_last_poll = true;
    session.poll_native_streaming().await.unwrap();
    control.wait_for_entry().await;
    assert!(session.native_poll_outstanding > 0);

    tokio::time::timeout(Duration::from_secs(5), session.handle_binary(&vec![0; 640]))
        .await
        .expect("audio ingest must not wait for the slow Poll")
        .unwrap();
    assert_eq!(session.next_frame_seq, 2);

    control.release();
    await_worker_outcome(&mut session, NativeStreamingCommandKind::Poll).await;
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_streaming_warm_up_keeps_audio_admission_closed_until_ready() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let (gate, mut control) = WorkerGate::new();
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("slow-warm-ingest"),
            Box::new(ControlledWarmNativeSession {
                inner: TestServerNativeSession::new(session.session_id.0.clone()),
                warm_gate: Some(gate),
                warm_calls: Arc::clone(&warm_calls),
            }),
        )
        .await
        .unwrap();
    session.required_stage_readiness = RequiredStageReadinessBarrier::for_session(false);

    tokio::time::timeout(
        Duration::from_secs(5),
        session.send_native_streaming_command(NativeStreamingCommand::Warm),
    )
    .await
    .expect("Warm must be queued asynchronously, not awaited inline")
    .unwrap();
    control.wait_for_entry().await;

    assert!(session.handle_binary(&vec![0; 640]).await.is_err());
    assert!(session.carry.is_empty());
    assert_eq!(session.next_frame_seq, 1);

    control.release();
    await_worker_outcome(&mut session, NativeStreamingCommandKind::Warm).await;
    assert_eq!(
        warm_calls.load(Ordering::Acquire),
        1,
        "Warm must pay the cold build before audio admission"
    );
    let pre_ready_events = collect_events(&mut event_receiver).await;
    assert_eq!(
        first_error_code(&pre_ready_events),
        Some(RealtimeErrorCode::StartupConfigError)
    );
    session
        .required_stage_readiness
        .mark_ready(RequiredStage::Asr)
        .expect("open ASR readiness after warm-up");
    session.handle_binary(&vec![0; 640]).await.unwrap();
    let event = recv_native_event(&mut session, &mut event_receiver).await;
    assert_eq!(event.event_type, "transcript.partial");
    assert_eq!(session.next_frame_seq, 2);
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_session_configured_reports_the_server_anonymous_speaker_stage() {
    let _openasr_device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let model_id = "moonshine-speaker-lifecycle-test";
    let pack_path = temp.path().join("moonshine-speaker-lifecycle-test.oasr");
    write_moonshine_streaming_fixture_pack(&pack_path, model_id);
    for anonymous_diarize in [false, true] {
        let runtime = ServerRuntime {
            backend: openasr_core::BackendKind::Native,
            native_execution: NativeExecutionSupervisor::default(),
            ffmpeg_bin: None,
            ffmpeg_bin_explicit: false,
            model_pack_path: Some(pack_path.clone()).into(),
        };
        let (event_sender, mut event_receiver) = mpsc::channel(16);
        let mut session = WsSession::new(runtime, test_distribution(), event_sender);
        session.test_native_streaming_session_factory =
            Some(ready_native_lifecycle_session_factory(
                session.session_id.clone(),
                model_id,
                true,
                false,
                false,
            ));
        session
            .start_session(StartSession {
                model: Some(model_id.to_string()),
                diarize: Some(anonymous_diarize),
                voice_id: Some(false),
                partial_results: Some(true),
                ..StartSession::default()
            })
            .await
            .unwrap();
        let events = collect_events(&mut event_receiver).await;
        assert_eq!(session.streaming_diarizer.is_some(), anonymous_diarize);
        assert!(
            events.iter().any(|event| matches!(&event.event,
                RealtimeEvent::Lifecycle(RealtimeLifecycleEvent::SessionConfigured(configured))
                    if configured.diarize == anonymous_diarize
            )),
            "session.configured must report server-owned anonymous speakers, not ASR Voice ID: {events:?}"
        );
        session.finish("client_closed", true).await.unwrap();
    }
}

#[tokio::test]
async fn session_start_honors_native_capacity_for_two_independent_tracks() {
    let _openasr_device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let model_id = "moonshine-dual-track-test";
    let pack_path = temp.path().join("moonshine-dual-track-test.oasr");
    write_moonshine_streaming_fixture_pack(&pack_path, model_id);
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::new(NonZeroUsize::new(2).unwrap()),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let mut sessions = Vec::new();
    for index in 0..3 {
        let (event_sender, mut event_receiver) = mpsc::channel(16);
        let mut session = WsSession::new(runtime.clone(), test_distribution(), event_sender);
        session.test_native_streaming_session_factory =
            Some(ready_native_lifecycle_session_factory(
                session.session_id.clone(),
                model_id,
                true,
                false,
                false,
            ));
        let result = session
            .start_session(StartSession {
                model: Some(model_id.to_string()),
                source_name: Some(format!("Track {index}")),
                partial_results: Some(true),
                ..StartSession::default()
            })
            .await;
        let events = collect_events(&mut event_receiver).await;
        if index < 2 {
            assert!(result.is_ok(), "admitted track {index} failed: {events:?}");
            assert!(
                events
                    .iter()
                    .any(|event| event.event_type == "audio.input.started")
            );
            sessions.push((session, event_receiver));
        } else {
            assert!(result.is_err(), "third track exceeded configured capacity");
            assert!(events.iter().any(|event| matches!(&event.event,
                RealtimeEvent::Error(RealtimeErrorEvent { message, recoverable: true, .. })
                    if message == crate::SERVER_BUSY_MESSAGE)));
        }
    }
    for (mut session, _receiver) in sessions {
        session.finish("client_closed", true).await.unwrap();
    }
    assert!(!runtime.native_execution.has_active_sessions());
}

#[tokio::test]
async fn session_start_waits_for_native_warm_without_publishing_lifecycle() {
    let _openasr_device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let model_id = "moonshine-readiness-barrier-test";
    let pack_path = temp.path().join("moonshine-readiness-barrier-test.oasr");
    write_moonshine_streaming_fixture_pack(&pack_path, model_id);
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(runtime, test_distribution(), event_sender);
    let lifecycle_factory = ready_native_lifecycle_session_factory(
        session.session_id.clone(),
        model_id,
        true,
        false,
        false,
    );
    let (warm_started_tx, warm_started_rx) = std::sync::mpsc::channel();
    let (warm_release_tx, warm_release_rx) = std::sync::mpsc::channel();
    let warm_release_rx = Arc::new(Mutex::new(warm_release_rx));
    session.test_native_streaming_session_factory = Some(Arc::new(move || {
        Ok(Box::new(GatedWarmNativeSession {
            inner: lifecycle_factory()?,
            warm_started: warm_started_tx.clone(),
            warm_release: Arc::clone(&warm_release_rx),
        }) as Box<dyn NativeAsrSession>)
    }));

    // Keep neutral-host DLL/driver cold initialization outside the assertion
    // clock. The contract below is the session lifecycle barrier, not a debug
    // build startup-performance budget; under the full parallel workspace
    // suite the first CPU/Vulkan module load can legitimately exceed it.
    tokio::task::spawn_blocking(|| drop(openasr_core::ggml_available_devices()))
        .await
        .expect("neutral backend initialization worker");

    let mut start = Box::pin(session.start_session(StartSession {
        model: Some(model_id.to_string()),
        source_name: Some("Live".to_string()),
        partial_results: Some(true),
        ..StartSession::default()
    }));
    // A neutral Windows host verifies and loads its bundled CPU/Vulkan
    // modules on the first runtime query. Debug builds can spend several
    // seconds in that one-time DLL/driver initialization before the native
    // session reaches its deliberately gated warm-up. Keep the assertion
    // bounded, but do not make the lifecycle contract depend on a 5-second
    // cold-loader budget that production release builds do not promise.
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            match warm_started_rx.try_recv() {
                Ok(()) => break,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    panic!("native warm worker exited before signalling readiness work")
                }
            }
            tokio::select! {
                result = start.as_mut() => {
                    panic!("session.start returned before gated warm-up: {result:?}")
                }
                () = tokio::time::sleep(Duration::from_millis(5)) => {}
            }
        }
    })
    .await
    .expect("session.start should reach native warm-up");

    assert!(
        event_receiver.try_recv().is_err(),
        "session lifecycle must remain unpublished while required warm-up is pending"
    );
    warm_release_tx.send(()).unwrap();
    start.as_mut().await.unwrap();
    drop(start);

    session
        .required_stage_readiness
        .ensure_audio_ready()
        .expect("successful native warm-up must open audio admission");
    let lifecycle = collect_events(&mut event_receiver)
        .await
        .into_iter()
        .map(|event| event.event_type)
        .collect::<Vec<_>>();
    assert_eq!(
        lifecycle,
        vec![
            "session.created",
            "session.configured",
            "audio.input.started"
        ]
    );
    session.handle_binary(&vec![0; 640]).await.unwrap();
    let event = recv_native_event(&mut session, &mut event_receiver).await;
    assert_eq!(event.event_type, "transcript.partial");
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_warm_failure_is_startup_fatal_and_publishes_no_lifecycle_or_audio() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session.required_stage_readiness = RequiredStageReadinessBarrier::for_session(false);
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("warm-failure-readiness"),
            Box::new(WarmFailingNativeSession {
                inner: TestServerNativeSession::new(session.session_id.0.clone()),
            }),
        )
        .await
        .expect("attach warm-failing fixture");

    let result = session
        .complete_native_streaming_readiness(Vec::new())
        .await;

    assert!(result.is_err());
    assert!(session.carry.is_empty());
    assert_eq!(session.next_frame_seq, 1);
    assert_eq!(session.next_frame_start_ms, 0);
    assert!(session.handle_binary(&vec![0; 640]).await.is_err());
    assert!(session.carry.is_empty());
    assert_eq!(session.next_frame_seq, 1);
    let events = collect_events(&mut event_receiver).await;
    assert_eq!(
        first_error_code(&events),
        Some(RealtimeErrorCode::BackendCrashed)
    );
    assert!(
        !events.iter().any(|event| matches!(
            event.event_type,
            "session.created" | "session.configured" | "audio.input.started"
        )),
        "warm-up failure must not publish an audio-ready lifecycle"
    );
    if let Some(worker) = session.native_streaming.take() {
        worker.detach_cancel();
    }
}

#[tokio::test]
async fn native_streaming_warm_up_runs_immediately_and_once_per_worker() {
    // Two Warm commands with no idle-unload between them must still collapse
    // to one real warm-up; take the shared generation lock so a concurrently
    // running idle-unload-generation test cannot bump the process-wide
    // counter mid-window and make this one flake (see
    // `native_unload_generation_test_lock`'s doc comment).
    let _generation_lock = crate::idle_activity::native_unload_generation_test_lock().await;
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let warm_calls = Arc::new(AtomicUsize::new(0));
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("warm-once"),
            Box::new(ControlledWarmNativeSession {
                inner: TestServerNativeSession::new(session.session_id.0.clone()),
                warm_gate: None,
                warm_calls: Arc::clone(&warm_calls),
            }),
        )
        .await
        .unwrap();

    // Warm runs immediately (no idle grace) so the cold build is paid before
    // the first real decode; a second Warm on the same worker thread is a
    // no-op.
    session
        .send_native_streaming_command(NativeStreamingCommand::Warm)
        .await
        .unwrap();
    session
        .send_native_streaming_command(NativeStreamingCommand::Warm)
        .await
        .unwrap();
    await_worker_outcome(&mut session, NativeStreamingCommandKind::Warm).await;
    await_worker_outcome(&mut session, NativeStreamingCommandKind::Warm).await;
    assert_eq!(warm_calls.load(Ordering::Acquire), 1);
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn boot_native_warmup_runs_in_background_without_blocking_a_concurrent_task() {
    // Exercises `attach_and_run_boot_warmup` (the session-agnostic half of
    // `spawn_boot_native_warmup`, which `serve_with_launch_options` fires
    // right after bind) against an artificially slow fake session, in place
    // of a real (and much harder to slow down predictably in a test) model
    // pack. This is the property that actually matters for
    // "/health must not wait on warm-up": whatever spawns this must get
    // control back immediately, and anything else the runtime schedules
    // concurrently must not be starved by the slow warm-up.
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let (gate, mut control) = WorkerGate::new();
    let session = Box::new(ControlledWarmNativeSession {
        inner: TestServerNativeSession::new("boot-warmup-nonblocking"),
        warm_gate: Some(gate),
        warm_calls: Arc::clone(&warm_calls),
    });
    let key = test_native_streaming_worker_key("boot-warmup-nonblocking");

    let warmup_handle = tokio::spawn(attach_and_run_boot_warmup(key, session, Default::default()));
    control.wait_for_entry().await;
    let concurrent = tokio::spawn(async { 1 + 1 });
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(5), concurrent)
            .await
            .unwrap()
            .unwrap(),
        2
    );
    assert!(!warmup_handle.is_finished());
    control.release();

    warmup_handle
        .await
        .expect("boot warmup task must not panic")
        .expect("boot warmup must succeed");
    assert_eq!(
        warm_calls.load(Ordering::Acquire),
        1,
        "the slow warm-up must actually have run to completion"
    );
}

#[tokio::test]
async fn boot_native_warmup_skips_when_the_runtime_slot_is_occupied() {
    let temp = tempfile::tempdir().unwrap();
    let pack_path = temp.path().join("boot-warmup-capacity-skip.oasr");
    write_xasr_streaming_fixture_pack(&pack_path, "boot-warmup-capacity-skip");
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::new(NonZeroUsize::new(1).unwrap()),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let occupied_slot = runtime
        .acquire_native_execution("test-content", None)
        .expect("fixture runtime must admit the active native session");

    let _ = tokio::time::timeout(
        Duration::from_millis(100),
        warm_up_default_native_streaming_worker(runtime.clone()),
    )
    .await
    .expect("boot warm-up must skip instead of waiting for a busy model slot");

    assert!(
        runtime
            .acquire_native_execution("test-content", None)
            .is_err(),
        "the only capacity slot must still belong to the active native session"
    );
    drop(occupied_slot);
    assert!(
        runtime
            .acquire_native_execution("test-content", None)
            .is_ok(),
        "skipped boot warm-up must not retain a capacity permit"
    );
}

#[test]
fn boot_native_warmup_cannot_claim_a_stale_path_during_activation() {
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(PathBuf::from("stale-boot-warmup.oasr")).into(),
    };
    let activation = runtime
        .begin_native_activation()
        .expect("fixture activation barrier");

    let error = futures_util::FutureExt::now_or_never(warm_up_default_native_streaming_worker(
        runtime.clone(),
    ))
    .expect("activation conflict must be reported without suspending")
    .expect_err("boot warmup must not inspect or start the old active path");
    assert!(
        error.contains("activation"),
        "the conflict must identify the active publication transition: {error}"
    );
    drop(activation);
}

#[tokio::test]
async fn boot_warmup_does_not_consume_the_user_session_slot() {
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let (gate, mut control) = WorkerGate::new();
    let session = Box::new(ControlledWarmNativeSession {
        inner: TestServerNativeSession::new("boot-warmup-no-permit"),
        warm_gate: Some(gate),
        warm_calls: Arc::clone(&warm_calls),
    });
    let key = test_native_streaming_worker_key("boot-warmup-no-permit");
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::new(NonZeroUsize::new(1).unwrap()),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: None.into(),
    };
    let handle = tokio::spawn(attach_and_run_boot_warmup(
        key,
        session,
        runtime.native_execution.clone(),
    ));
    control.wait_for_entry().await;
    let permit = runtime
        .acquire_native_execution("native:boot-warmup-no-permit", None)
        .expect("boot warmup must not occupy the user session slot");
    drop(permit);
    control.release();
    handle
        .await
        .expect("boot warmup task must not panic")
        .expect("boot warmup must succeed");
    assert_eq!(warm_calls.load(Ordering::Acquire), 1);
}

#[tokio::test]
async fn wait_while_native_warmup_in_flight_unblocks_when_lease_drops() {
    let lease = try_begin_native_warmup().expect("warmup lease must be free");
    let waiter = tokio::spawn(async {
        wait_while_native_warmup_in_flight(&ServerRuntime::default()).await;
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        !waiter.is_finished(),
        "waiter must block while the warmup lease is held"
    );
    drop(lease);
    tokio::time::timeout(Duration::from_millis(200), waiter)
        .await
        .expect("waiter must unblock when the warmup lease drops")
        .expect("waiter must not panic");
}

#[tokio::test]
async fn boot_attestation_wait_covers_preparation_before_the_inner_warmup_lease() {
    let runtime = ServerRuntime::default();
    let boot = runtime.model_pack_path.begin_boot_attestation();
    assert!(!native_warmup_in_flight());
    let async_runtime = runtime.clone();
    let async_waiter = tokio::spawn(async move {
        wait_while_native_warmup_in_flight(&async_runtime).await;
        async_runtime.model_pack_path.current_snapshot()
    });
    let blocking_runtime = runtime.clone();
    let blocking_waiter = tokio::task::spawn_blocking(move || {
        wait_while_native_warmup_in_flight_blocking(&blocking_runtime);
        blocking_runtime.model_pack_path.current_snapshot()
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(!async_waiter.is_finished());
    assert!(!blocking_waiter.is_finished());
    runtime
        .model_pack_path
        .set_legacy_binding(Some(PathBuf::from("attested-boot-fixture.oasr")), None);
    let published = runtime.model_pack_path.current_snapshot();
    drop(boot);
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), async_waiter)
            .await
            .unwrap()
            .unwrap(),
        published
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), blocking_waiter)
            .await
            .unwrap()
            .unwrap(),
        published
    );
}

#[tokio::test]
async fn health_answers_immediately_while_boot_warmup_is_artificially_slow() {
    use tower::ServiceExt;

    // The literal /health acceptance: with the boot warm-up artificially
    // slowed (injected slow mock), a real GET /health through the real router
    // must still answer immediately -- warm-up must never sit anywhere on the
    // health path.
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let (gate, mut control) = WorkerGate::new();
    let session = Box::new(ControlledWarmNativeSession {
        inner: TestServerNativeSession::new("health-vs-slow-warmup"),
        warm_gate: Some(gate),
        warm_calls: Arc::clone(&warm_calls),
    });
    let key = test_native_streaming_worker_key("health-vs-slow-warmup");
    let warmup_handle = tokio::spawn(attach_and_run_boot_warmup(key, session, Default::default()));

    control.wait_for_entry().await;
    let app = crate::app_with_runtime(ServerRuntime::default());
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        app.oneshot(
            axum::http::Request::builder()
                .uri("/health")
                .body(axum::body::Body::empty())
                .expect("build health request"),
        ),
    )
    .await
    .expect("/health must answer while warm-up is still running, not after it")
    .expect("/health request must succeed");
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    assert!(!warmup_handle.is_finished());
    control.release();

    warmup_handle
        .await
        .expect("boot warmup task must not panic")
        .expect("boot warmup must succeed");
    assert_eq!(warm_calls.load(Ordering::Acquire), 1);
}

#[tokio::test]
async fn boot_native_warmup_leaves_the_worker_thread_warm_for_the_next_real_attach() {
    // Confirms warm-up dedup: a boot warm-up and a subsequent
    // real WS attach on the SAME worker key share the one thread-local
    // `WARMED_AT_GENERATION` gate (`warm_up_native_streaming_session_once`)
    // -- the real session's own `Warm` command must be a no-op, not a second
    // cold build, as long as no idle-unload has happened in between (see
    // `native_streaming_warm_up_rewarms_after_idle_unload_bumps_the_generation`
    // for that case). Takes the shared generation lock for the same reason as
    // `native_streaming_warm_up_runs_immediately_and_once_per_worker`: this
    // spans two attaches expecting one warm-up, so a concurrent generation
    // bump from another test would otherwise flake it.
    let _generation_lock = crate::idle_activity::native_unload_generation_test_lock().await;
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let key = test_native_streaming_worker_key("boot-warmup-reuse");

    let boot_session = Box::new(ControlledWarmNativeSession {
        inner: TestServerNativeSession::new("boot-warmup-reuse-boot"),
        warm_gate: None,
        warm_calls: Arc::clone(&warm_calls),
    });
    attach_and_run_boot_warmup(key.clone(), boot_session, Default::default())
        .await
        .expect("boot warmup must succeed");
    assert_eq!(warm_calls.load(Ordering::Acquire), 1);

    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut real_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    real_session
        .attach_native_streaming_session(
            key,
            Box::new(ControlledWarmNativeSession {
                inner: TestServerNativeSession::new(real_session.session_id.0.clone()),
                warm_gate: None,
                warm_calls: Arc::clone(&warm_calls),
            }),
        )
        .await
        .unwrap();
    real_session
        .send_native_streaming_command(NativeStreamingCommand::Warm)
        .await
        .unwrap();
    await_worker_outcome(&mut real_session, NativeStreamingCommandKind::Warm).await;

    assert_eq!(
        warm_calls.load(Ordering::Acquire),
        1,
        "the real session's own Warm must be a no-op on the already-warmed \
         worker thread -- warm_up() must not run a second time"
    );
    real_session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn boot_native_warmup_preserves_the_first_failure_message() {
    let key = test_native_streaming_worker_key("boot-warmup-failure-diagnostic");
    let session = Box::new(WarmFailingNativeSession {
        inner: TestServerNativeSession::new("boot-warmup-failure-diagnostic"),
    });

    let error = attach_and_run_boot_warmup(key, session, Default::default())
        .await
        .expect_err("the warm-up fixture must fail");

    assert!(
        error.contains("simulated warm-up allocation failure"),
        "the boot task must preserve the worker's first causal error: {error}"
    );
}

#[test]
fn boot_native_warmup_log_value_stays_on_one_line_without_losing_boundaries() {
    assert_eq!(
        single_line_log_value("first\r\nsecond\nthird"),
        "first\\r\\nsecond\\nthird"
    );
}

#[tokio::test]
async fn native_streaming_warm_up_stays_once_across_reattach_without_an_idle_unload() {
    // Companion to the generation-bump regression test below: two separate
    // attaches on the SAME worker key, with no idle-unload in between, must
    // still share the one warm-up -- the generation-keyed gate must not
    // regress the plain reuse case `boot_native_warmup_leaves_the_worker_\
    // thread_warm_for_the_next_real_attach` already covers for the
    // boot-warmup/real-attach pairing.
    let _generation_lock = crate::idle_activity::native_unload_generation_test_lock().await;
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let key = test_native_streaming_worker_key("warm-once-across-reattach-no-unload");
    let residency_key = key.residency_key.clone();

    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut first_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    first_session
        .attach_native_streaming_session(
            key.clone(),
            Box::new(ControlledWarmNativeSession {
                inner: TestServerNativeSession::new(first_session.session_id.0.clone()),
                warm_gate: None,
                warm_calls: Arc::clone(&warm_calls),
            }),
        )
        .await
        .unwrap();
    first_session
        .send_native_streaming_command(NativeStreamingCommand::Warm)
        .await
        .unwrap();
    await_worker_outcome(&mut first_session, NativeStreamingCommandKind::Warm).await;
    assert_eq!(warm_calls.load(Ordering::Acquire), 1);
    first_session.finish("client_closed", true).await.unwrap();

    // A conservative activation rollback may remove this identity's health
    // marker without unloading its already-warm worker. The next attach's TLS
    // fast path must restore the exact marker while still avoiding a second
    // warm_up() call.
    crate::idle_activity::forget_native_model_residency(&residency_key);
    assert!(!crate::idle_activity::native_model_is_resident(
        &residency_key
    ));

    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut second_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    second_session
        .attach_native_streaming_session(
            key,
            Box::new(ControlledWarmNativeSession {
                inner: TestServerNativeSession::new(second_session.session_id.0.clone()),
                warm_gate: None,
                warm_calls: Arc::clone(&warm_calls),
            }),
        )
        .await
        .unwrap();
    second_session
        .send_native_streaming_command(NativeStreamingCommand::Warm)
        .await
        .unwrap();
    await_worker_outcome(&mut second_session, NativeStreamingCommandKind::Warm).await;
    assert_eq!(
        warm_calls.load(Ordering::Acquire),
        1,
        "no idle-unload happened between the two attaches, so the second \
         attach's Warm must still be a no-op on the reused worker thread"
    );
    assert!(crate::idle_activity::native_model_is_resident(
        &residency_key
    ));
    second_session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_streaming_warm_up_rewarms_after_idle_unload_bumps_the_generation() {
    // Regression test for the WARMED/idle-unload race: an opt-in
    // `idle_unload` policy can evict the resident runtime well before the
    // decode worker OS thread's own (much longer) hard-release threshold, so
    // the worker thread stays alive with a stale "already warmed" bit while
    // the runtime it warmed is gone. Simulates that by bumping the process-
    // wide unload generation directly (what the real `idle_unload` reaper
    // does right after calling `unload_idle_native_model_runtime_caches`)
    // between two attaches on the same worker key, and asserts the second
    // attach's `Warm` actually re-runs `warm_up()` instead of reading the
    // stale flag.
    let _generation_lock = crate::idle_activity::native_unload_generation_test_lock().await;
    let warm_calls = Arc::new(AtomicUsize::new(0));
    let key = test_native_streaming_worker_key("rewarm-after-idle-unload-generation-bump");

    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut first_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    first_session
        .attach_native_streaming_session(
            key.clone(),
            Box::new(ControlledWarmNativeSession {
                inner: TestServerNativeSession::new(first_session.session_id.0.clone()),
                warm_gate: None,
                warm_calls: Arc::clone(&warm_calls),
            }),
        )
        .await
        .unwrap();
    first_session
        .send_native_streaming_command(NativeStreamingCommand::Warm)
        .await
        .unwrap();
    await_worker_outcome(&mut first_session, NativeStreamingCommandKind::Warm).await;
    assert_eq!(warm_calls.load(Ordering::Acquire), 1);
    first_session.finish("client_closed", true).await.unwrap();

    // Simulate an `idle_unload` firing between the two attaches: the worker
    // OS thread for `key` is still alive (attach/detach never tears it
    // down on its own), but the resident runtime it warmed is now gone.
    crate::idle_activity::bump_native_unload_generation();

    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut second_session =
        WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    second_session
        .attach_native_streaming_session(
            key,
            Box::new(ControlledWarmNativeSession {
                inner: TestServerNativeSession::new(second_session.session_id.0.clone()),
                warm_gate: None,
                warm_calls: Arc::clone(&warm_calls),
            }),
        )
        .await
        .unwrap();
    second_session
        .send_native_streaming_command(NativeStreamingCommand::Warm)
        .await
        .unwrap();
    await_worker_outcome(&mut second_session, NativeStreamingCommandKind::Warm).await;
    assert_eq!(
        warm_calls.load(Ordering::Acquire),
        2,
        "a generation bump between attaches must force a real re-warm, not \
         reuse a stale thread-local WARMED_AT_GENERATION flag from before \
         the idle-unload evicted the resident runtime"
    );
    second_session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn attached_native_streaming_session_keeps_the_global_activity_tracker_non_idle() {
    // Integration counterpart of the isolated tracker-logic unit tests in
    // `idle_activity.rs`: proves the real attach/release call sites in
    // `native_worker.rs` (`native_streaming_worker_for_key` /
    // `spawn_native_streaming_worker`) actually drive the process-wide
    // tracker the `idle_unload` reaper reads. Only asserts the "never idle
    // while active" direction against the real (process-wide, shared with
    // every other test in this crate) tracker -- the only direction that
    // stays deterministic under test parallelism, and exactly the safety
    // property that matters: an active session must never be raced by an
    // idle-triggered unload.
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("activity-tracker-stays-non-idle"),
            Box::new(TestServerNativeSession::new(session.session_id.0.clone())),
        )
        .await
        .unwrap();

    assert!(
        !crate::idle_activity::native_activity_is_idle_for(Instant::now(), Duration::ZERO),
        "a live attach must never read idle, even against a zero threshold"
    );

    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn failed_native_streaming_attach_send_retires_the_activity_guard() {
    // Regression test for the must-fix bug in
    // `NativeStreamingDecodeWorker::attach`: its error branch (hit when
    // `worker.sender.send(Attach).await` fails -- e.g. a reused worker died
    // between `native_streaming_worker_for_key`'s registry `is_closed` check
    // and the send actually landing) used to call only `worker.state.release()`
    // and skip the paired `idle_activity::native_activity_exit()`, permanently
    // pinning the process-wide native activity tracker non-idle and silently
    // disabling `idle_unload` for the rest of the daemon's lifetime, with no
    // log or error surfaced anywhere.
    //
    // `NativeStreamingWorkerHandle::activity` and the `Attach` message's
    // `AttachToken` now carry that accounting as a `SharedNativeActivityGuard`
    // value instead of two hand-paired free-function calls: it either rides
    // into the worker thread inside a successfully delivered `Attach` message
    // (retired there once the session finishes -- see
    // `attached_native_streaming_session_keeps_the_global_activity_tracker_\
    // non_idle` above), or -- if delivery fails -- drops along with the
    // returned `SendError`, right where the old code silently dropped only the
    // message and forgot the guard. (It is `Clone`-able so a decode watchdog,
    // same-key preemption, or the owning WS's own disconnect path can force an
    // early release too, but nothing here exercises that -- see the
    // watchdog/preemption tests instead.)
    //
    // Reproduces a failed send deterministically (no timing race needed) by
    // sending directly into a channel whose receiver was already dropped,
    // which is exactly what a dead worker's `sender` looks like from the
    // caller's side once `send` actually executes. This test's own guard is
    // the only activity token it creates and never spawns any worker thread
    // or shared-registry entry another concurrently running test could
    // perturb, so the "now idle" assertion below is deterministic under
    // `cargo nextest`'s per-test process isolation (the project's mandated
    // test runner); it can only be racy against unrelated concurrently
    // running tests under plain `cargo test`'s in-process thread
    // parallelism, same caveat as the sibling test above.
    let (sender, receiver) = mpsc::channel::<NativeStreamingWorkerMessage>(1);
    drop(receiver);

    let activity = crate::idle_activity::SharedNativeActivityGuard::new();
    assert!(
        !crate::idle_activity::native_activity_is_idle_for(Instant::now(), Duration::ZERO),
        "must not read idle immediately after entering activity"
    );

    let (_command_tx, command_rx) = mpsc::channel(1);
    let (outcome_tx, _outcome_rx) = mpsc::channel(1);
    // Move the activity guard into this attach's token, exactly as
    // `NativeStreamingDecodeWorker::attach` does; when the failed send's
    // returned message drops below, the token (the sole `Arc` clone here)
    // drops with it, dropping the guard and retiring the count.
    let token = AttachToken::new(activity, None);
    let send_result = sender
        .send(NativeStreamingWorkerMessage::Attach {
            session: Box::new(TestServerNativeSession::new(
                "failed-attach-send-activity-guard",
            )),
            commands: command_rx,
            outcomes: outcome_tx,
            finalize_requested: Arc::new(AtomicBool::new(false)),
            token,
            completion: NativeStreamingCompletion::new().1,
        })
        .await;
    assert!(
        send_result.is_err(),
        "sending into a channel with no live receiver must fail, exactly like \
         the reused-worker-died-mid-attach race this test stands in for"
    );
    // Mirrors production: `NativeStreamingDecodeWorker::attach` does not keep
    // the `SendError` around either, it just observes `is_err()` and lets the
    // value (message, guard included) drop.
    drop(send_result);

    assert!(
        crate::idle_activity::native_activity_is_idle_for(Instant::now(), Duration::ZERO),
        "a failed attach send must still retire the activity guard, so \
         idle_unload can go on to fire instead of being silently disabled \
         for the rest of the process's life"
    );
}

#[tokio::test]
async fn native_streaming_finalize_keeps_session_open_for_next_utterance() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("multi-finalize"),
            Box::new(MultiFinalizeNativeSession {
                inner: TestServerNativeSession::new(session.session_id.0.clone()),
                utterance_index: 1,
            }),
        )
        .await
        .unwrap();

    session.handle_binary(&vec![0; 640]).await.unwrap();
    let first_partial = recv_native_event(&mut session, &mut event_receiver).await;
    match first_partial.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(partial)) => {
            assert_eq!(partial.utterance_id.0, "utt_native_000001");
            assert_eq!(partial.text, "partial 1");
        }
        other => panic!("expected first partial, got {other:?}"),
    }

    let (_, first_final) = session
        .native_streaming_command(NativeStreamingCommand::Finalize)
        .await
        .unwrap();
    assert_eq!(first_final.len(), 1);
    match &first_final[0].event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(final_)) => {
            assert_eq!(final_.utterance_id.0, "utt_native_000001");
            assert_eq!(final_.text, "final 1");
        }
        other => panic!("expected first final, got {other:?}"),
    }
    assert!(session.native_streaming.is_some());
    assert!(!session.closed);

    session.handle_binary(&vec![0; 640]).await.unwrap();
    let second_partial = recv_native_event(&mut session, &mut event_receiver).await;
    match second_partial.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(partial)) => {
            assert_eq!(partial.utterance_id.0, "utt_native_000002");
            assert_eq!(partial.text, "partial 2");
        }
        other => panic!("expected second partial, got {other:?}"),
    }

    let (_, second_final) = session
        .native_streaming_command(NativeStreamingCommand::Finalize)
        .await
        .unwrap();
    assert_eq!(second_final.len(), 1);
    match &second_final[0].event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(final_)) => {
            assert_eq!(final_.utterance_id.0, "utt_native_000002");
            assert_eq!(final_.text, "final 2");
        }
        other => panic!("expected second final, got {other:?}"),
    }
    assert!(session.native_streaming.is_some());
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_streaming_silence_does_not_queue_poll() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let vad = VadConfig {
        mode: VadMode::Energy,
        energy_threshold: 0.02,
        ..VadConfig::default()
    };
    start_test_session_with_vad(&mut session, "Live", vad)
        .await
        .unwrap();
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("silence-no-poll"),
            Box::new(ControlledPollNativeSession {
                session_id: session.session_id.0.clone(),
                poll_gate: None,
                poll_calls: None,
            }),
        )
        .await
        .unwrap();

    session.handle_binary(&vec![0; 640]).await.unwrap();
    assert!(!session.native_had_speech_since_last_poll);
    session.poll_native_streaming().await.unwrap();
    assert_eq!(session.native_poll_outstanding, 0);
    assert_eq!(session.native_poll_outstanding, 0);
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_streaming_poll_is_single_flight_and_preserves_latest_speech() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let poll_calls = Arc::new(AtomicUsize::new(0));
    let (gate, mut control) = WorkerGate::new();
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("poll-single-flight"),
            Box::new(ControlledPollNativeSession {
                session_id: session.session_id.0.clone(),
                poll_gate: Some(gate),
                poll_calls: Some(Arc::clone(&poll_calls)),
            }),
        )
        .await
        .unwrap();

    session.native_had_speech_since_last_poll = true;
    session.poll_native_streaming().await.unwrap();
    control.wait_for_entry().await;
    assert_eq!(session.native_poll_outstanding, 1);
    assert!(session.native_poll_outstanding > 0);

    session.native_had_speech_since_last_poll = true;
    session.poll_native_streaming().await.unwrap();
    assert_eq!(
        session.native_poll_outstanding, 1,
        "second Poll must not queue behind an in-flight heavy decode"
    );
    assert!(
        session.native_had_speech_since_last_poll,
        "latest speech should remain pending for the next tick"
    );

    control.release();
    await_worker_outcome(&mut session, NativeStreamingCommandKind::Poll).await;
    assert_eq!(session.native_poll_outstanding, 0);
    assert!(session.native_had_speech_since_last_poll);
    session.finish("client_closed", true).await.unwrap();
    assert_eq!(poll_calls.load(Ordering::Acquire), 1);
}

#[tokio::test]
async fn native_streaming_skips_queued_poll_when_finalize_is_pending() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let poll_calls = Arc::new(AtomicUsize::new(0));
    let (gate, mut control) = WorkerGate::new();
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("skip-poll-before-finalize"),
            Box::new(BlockingPushPollNativeSession {
                session_id: session.session_id.0.clone(),
                push_gate: Some(gate),
                poll_calls: Arc::clone(&poll_calls),
            }),
        )
        .await
        .unwrap();

    session
        .send_native_streaming_command(NativeStreamingCommand::PushAudio(frame(0, 0, 0)))
        .await
        .unwrap();
    control.wait_for_entry().await;
    session.native_had_speech_since_last_poll = true;
    session.poll_native_streaming().await.unwrap();
    assert_eq!(session.native_poll_outstanding, 1);

    session
        .send_native_streaming_command(NativeStreamingCommand::Finalize)
        .await
        .unwrap();
    control.release();
    await_worker_outcome(&mut session, NativeStreamingCommandKind::Finalize).await;
    assert_eq!(
        poll_calls.load(Ordering::Acquire),
        0,
        "queued Poll must be skipped once Finalize is pending"
    );
    assert_eq!(session.native_poll_outstanding, 0);
    assert_eq!(session.native_poll_outstanding, 0);
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_streaming_poll_uses_raw_speech_before_vad_start_debounce() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let vad = VadConfig {
        mode: VadMode::Energy,
        speech_start_ms: 1_000,
        energy_threshold: 0.02,
        ..VadConfig::default()
    };
    start_test_session_with_vad(&mut session, "Live", vad)
        .await
        .unwrap();
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("raw-speech-gate"),
            Box::new(ControlledPollNativeSession {
                session_id: session.session_id.0.clone(),
                poll_gate: None,
                poll_calls: None,
            }),
        )
        .await
        .unwrap();

    session
        .handle_binary(&pcm16_frame_bytes(16_000))
        .await
        .unwrap();
    let mut event_types = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        event_types.push(event.event_type);
    }
    assert!(
        !event_types.contains(&"vad.speech_started"),
        "one raw speech-positive frame must not satisfy speech_start debounce"
    );
    assert!(session.native_had_speech_since_last_poll);

    session.poll_native_streaming().await.unwrap();
    assert!(
        session.native_poll_outstanding > 0,
        "raw speech must gate the first Poll before vad.speech_started"
    );
    assert!(!session.native_had_speech_since_last_poll);

    await_worker_outcome(&mut session, NativeStreamingCommandKind::Poll).await;
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
#[ignore = "requires OPENASR_NATIVE_STREAMING_SMOKE_PACK and OPENASR_NATIVE_STREAMING_SMOKE_WAV"]
async fn native_realtime_server_smoke_with_real_qwen_pack() {
    let _openasr_device = isolate_openasr_device();
    let pack_path = required_env_path("OPENASR_NATIVE_STREAMING_SMOKE_PACK");
    let wav_path = required_env_path("OPENASR_NATIVE_STREAMING_SMOKE_WAV");
    let max_ms = std::env::var("OPENASR_NATIVE_STREAMING_SMOKE_MAX_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(5_000);
    let poll_ms = std::env::var("OPENASR_NATIVE_STREAMING_SMOKE_POLL_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(NATIVE_STREAMING_POLL_INTERVAL.as_millis() as u64);
    let max_first_partial_end_ms = env_u64(
        "OPENASR_NATIVE_STREAMING_SMOKE_MAX_FIRST_PARTIAL_END_MS",
        1_200,
    );
    let max_first_partial_wall_ms = env_u64(
        "OPENASR_NATIVE_STREAMING_SMOKE_MAX_FIRST_PARTIAL_WALL_MS",
        120_000,
    );
    let max_final_wall_ms = env_u64("OPENASR_NATIVE_STREAMING_SMOKE_MAX_FINAL_WALL_MS", 120_000);
    let max_first_partial_prefix_wer = env_f64(
        "OPENASR_NATIVE_STREAMING_SMOKE_MAX_FIRST_PARTIAL_PREFIX_WER",
        0.0,
    );
    let max_session_start_ms = env_u64(
        "OPENASR_NATIVE_STREAMING_SMOKE_MAX_SESSION_START_MS",
        120_000,
    );
    let pre_audio_idle_ms = env_u64("OPENASR_NATIVE_STREAMING_SMOKE_PRE_AUDIO_IDLE_MS", 0);
    let frame_pace_ms = env_u64("OPENASR_NATIVE_STREAMING_SMOKE_FRAME_PACE_MS", 0);
    let expected_final_text = std::env::var("OPENASR_NATIVE_STREAMING_SMOKE_EXPECTED_FINAL")
        .ok()
        .filter(|value| !value.trim().is_empty());
    let samples = read_wav_mono_16k_pcm16(&wav_path).unwrap();
    let sample_count = samples
        .len()
        .min((max_ms as usize).saturating_mul(16).max(320));
    let (event_sender, mut event_receiver) = mpsc::channel(512);
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let mut session = WsSession::new(runtime, test_distribution(), event_sender);
    session.native_decode_timeout_override = Some(Duration::from_secs(180));
    let session_start_started = Instant::now();
    session
        .handle_text(
            r#"{"type":"session.start","session":{"model":"qwen3-asr-0.6b","source_name":"Live","partial_results":true,"vad":{"engine":"energy","speech_start_ms":40,"speech_stop_ms":240,"pre_roll_ms":320,"energy_threshold":0.001}}}"#,
        )
        .await
        .unwrap();
    let session_start_ms = session_start_started.elapsed().as_millis() as u64;
    assert!(
        session_start_ms <= max_session_start_ms,
        "session.start took {session_start_ms}ms, above {max_session_start_ms}ms; required-stage preparation must finish before audio admission"
    );
    session
        .required_stage_readiness
        .ensure_audio_ready()
        .expect("real runtime warm-up must open the ASR readiness barrier");
    assert!(
        !session
            .native_command_watchdogs
            .iter()
            .any(|(kind, _)| *kind == NativeStreamingCommandKind::Warm),
        "session.start must not return with native warm-up still pending"
    );

    let frame_samples = 320;
    let poll_every_frames = poll_ms.div_ceil(20).max(1) as usize;
    let mut events = Vec::new();
    let pre_audio_idle_started = Instant::now();
    if pre_audio_idle_ms > 0 {
        // Warm-up is now part of session.start. Preserve this knob as a true
        // post-readiness idle interval so the smoke can also prove that a
        // prepared resident session remains usable before its first frame.
        tokio::time::sleep(Duration::from_millis(pre_audio_idle_ms)).await;
        session.drain_native_streaming_outcomes().await.unwrap();
        while let Ok(event) = event_receiver.try_recv() {
            events.push(event);
        }
    }
    let pre_audio_waited_ms = pre_audio_idle_started.elapsed().as_millis() as u64;
    let warm_pending_after_pre_audio_idle = session
        .native_command_watchdogs
        .iter()
        .any(|(kind, _)| *kind == NativeStreamingCommandKind::Warm);
    assert!(
        !warm_pending_after_pre_audio_idle,
        "audio admission cannot open while real runtime warm-up is pending"
    );
    let audio_started_at = Instant::now();
    let mut first_partial_wall_ms = None;
    let mut final_wall_ms = None;
    let drain_forwarded_events =
        |receiver: &mut mpsc::Receiver<RealtimeEventEnvelope>,
         events: &mut Vec<RealtimeEventEnvelope>,
         first_partial_wall_ms: &mut Option<u64>,
         final_wall_ms: &mut Option<u64>| {
            while let Ok(event) = receiver.try_recv() {
                if first_partial_wall_ms.is_none()
                    && matches!(
                        &event.event,
                        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(_))
                    )
                {
                    *first_partial_wall_ms = Some(audio_started_at.elapsed().as_millis() as u64);
                }
                if final_wall_ms.is_none()
                    && matches!(
                        &event.event,
                        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(_))
                    )
                {
                    *final_wall_ms = Some(audio_started_at.elapsed().as_millis() as u64);
                }
                events.push(event);
            }
        };
    for (index, chunk) in samples[..sample_count].chunks(frame_samples).enumerate() {
        let mut frame = chunk.to_vec();
        if frame.len() < frame_samples {
            frame.resize(frame_samples, 0);
        }
        session
            .handle_binary(&pcm16_samples_to_bytes(&frame))
            .await
            .unwrap();
        if (index + 1) % poll_every_frames == 0 {
            session.poll_native_streaming().await.unwrap();
        }
        session.drain_native_streaming_outcomes().await.unwrap();
        drain_forwarded_events(
            &mut event_receiver,
            &mut events,
            &mut first_partial_wall_ms,
            &mut final_wall_ms,
        );
        if frame_pace_ms > 0 {
            tokio::time::sleep(Duration::from_millis(frame_pace_ms)).await;
        }
    }

    for index in 0..30 {
        session.handle_binary(&vec![0; 640]).await.unwrap();
        if (index + 1) % poll_every_frames == 0 {
            session.poll_native_streaming().await.unwrap();
        }
        session.drain_native_streaming_outcomes().await.unwrap();
        drain_forwarded_events(
            &mut event_receiver,
            &mut events,
            &mut first_partial_wall_ms,
            &mut final_wall_ms,
        );
        if frame_pace_ms > 0 {
            tokio::time::sleep(Duration::from_millis(frame_pace_ms)).await;
        }
    }

    tokio::time::timeout(Duration::from_secs(180), async {
        loop {
            session.drain_native_streaming_outcomes().await.unwrap();
            drain_forwarded_events(
                &mut event_receiver,
                &mut events,
                &mut first_partial_wall_ms,
                &mut final_wall_ms,
            );
            if events
                .iter()
                .any(|event| event.event_type == "transcript.final")
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("real qwen server smoke should finalize");

    let partials = events
        .iter()
        .filter_map(|event| match &event.event {
            RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(partial)) => Some(partial),
            _ => None,
        })
        .collect::<Vec<_>>();
    let final_event = events
        .iter()
        .find_map(|event| match &event.event {
            RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(final_)) => Some(final_),
            _ => None,
        })
        .expect("server smoke must emit a final transcript");
    assert!(
        !partials.is_empty(),
        "server smoke must emit at least one native partial"
    );
    assert!(
        partials[0].end_ms <= max_first_partial_end_ms,
        "first partial ended at {}ms, above {}ms; text={:?}",
        partials[0].end_ms,
        max_first_partial_end_ms,
        partials[0].text
    );
    let first_partial_wall_ms =
        first_partial_wall_ms.expect("server smoke must record first partial wall latency");
    assert!(
        first_partial_wall_ms <= max_first_partial_wall_ms,
        "first partial wall latency was {first_partial_wall_ms}ms, above {max_first_partial_wall_ms}ms; text={:?}",
        partials[0].text
    );
    let final_wall_ms = final_wall_ms.expect("server smoke must record final wall latency");
    assert!(
        final_wall_ms <= max_final_wall_ms,
        "final wall latency was {final_wall_ms}ms, above {max_final_wall_ms}ms; text={:?}",
        final_event.text
    );
    assert!(
        events
            .iter()
            .any(|event| event.event_type == "vad.speech_stopped"),
        "server smoke must finalize from VAD speech_stop"
    );
    assert!(!final_event.text.trim().is_empty());
    if let Some(expected) = expected_final_text.as_deref() {
        assert_eq!(
            openasr_core::normalize_text(&final_event.text),
            openasr_core::normalize_text(expected),
            "native qwen server smoke final drifted"
        );
    }
    let prefix_reference = expected_final_text.as_deref().unwrap_or(&final_event.text);
    let first_partial_prefix_wer =
        openasr_core::word_prefix_error_rate(&partials[0].text, prefix_reference)
            .expect("first partial and final prefix must be non-empty");
    assert!(
        first_partial_prefix_wer <= max_first_partial_prefix_wer,
        "first partial prefix WER {first_partial_prefix_wer:.3} exceeded {max_first_partial_prefix_wer:.3}; first_partial={:?}; reference={:?}",
        partials[0].text,
        prefix_reference
    );
    eprintln!(
        "native server smoke: session_start_ms={}, pre_audio_waited_ms={}, frame_pace_ms={}, warm_pending_after_pre_audio_idle={}, partials={}, first_partial_end_ms={}, first_partial_wall_ms={}, final_wall_ms={}, first_partial_prefix_wer={:.3}, first_partial_text={}, final_text={}",
        session_start_ms,
        pre_audio_waited_ms,
        frame_pace_ms,
        warm_pending_after_pre_audio_idle,
        partials.len(),
        partials[0].end_ms,
        first_partial_wall_ms,
        final_wall_ms,
        first_partial_prefix_wer,
        partials[0].text.trim(),
        final_event.text.trim()
    );
    let finals = events
        .iter()
        .filter_map(|event| match &event.event {
            RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(final_)) => Some(final_),
            _ => None,
        })
        .collect::<Vec<_>>();
    eprintln!("  TOTAL segment finals = {}", finals.len());
    for (idx, final_) in finals.iter().enumerate() {
        eprintln!(
            "  final[{idx}] end_ms={} text={}",
            final_.end_ms,
            final_.text.trim()
        );
    }
    for (idx, partial) in partials.iter().enumerate() {
        eprintln!(
            "  partial[{idx}] end_ms={} text={}",
            partial.end_ms,
            partial.text.trim()
        );
    }
    if let Some(last) = partials.last() {
        let last_wer =
            openasr_core::word_prefix_error_rate(&last.text, prefix_reference).unwrap_or(1.0);
        eprintln!(
            "  LAST partial prefix WER vs final = {last_wer:.3}; last_partial_text={}",
            last.text.trim()
        );
    }
    session.finish("client_closed", true).await.unwrap();
}

#[tokio::test]
async fn native_streaming_finish_forwards_final_and_records_history() {
    let temp = tempfile::tempdir().unwrap();
    let openasr_home = temp.path().join("home");
    openasr_core::prepare_user_data(&openasr_home).unwrap();
    let distribution = DistributionContext::new(crate::DistributionRuntime {
        openasr_home: Some(openasr_home.clone()),
        catalog_url: None,
        catalog_local_override: None,
    });
    std::fs::create_dir_all(&openasr_home).unwrap();
    // History recording is governed by history_retention alone; auto_save
    // stays false to lock in that it does not gate history.
    std::fs::write(
        openasr_home.join("config.json"),
        serde_json::json!({
            "preferences": { "auto_save": false, "history_retention": "last5" }
        })
        .to_string(),
    )
    .unwrap();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), distribution, event_sender);
    session.controller = Some(started_controller(
        "rt_native_finish",
        "whisper-large-v3-turbo",
    ));
    session
        .attach_native_streaming_session(
            test_native_streaming_worker_key("finish-final"),
            Box::new(TestServerNativeSession::with_terminal_events(
                session.session_id.0.clone(),
            )),
        )
        .await
        .unwrap();

    session
        .finish_native_streaming_session(true, false)
        .await
        .unwrap();

    assert!(session.controller.is_some());
    assert!(session.native_streaming.is_none());
    assert!(session.closed);

    let events = collect_events(&mut event_receiver).await;
    let event_types = events
        .iter()
        .map(|event| event.event_type)
        .collect::<Vec<_>>();
    assert_eq!(
        event_types,
        vec![
            "transcript.final",
            "history.recorded",
            "audio.input.stopped",
            "session.closed"
        ]
    );
    assert_eq!(
        events.iter().map(|event| event.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    match &events[0].event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(final_event)) => {
            assert_eq!(final_event.text, "native final");
            assert_eq!(final_event.start_ms, 0);
            assert_eq!(final_event.end_ms, 20);
        }
        other => panic!("expected transcript.final, got {other:?}"),
    }
    match &events[1].event {
        RealtimeEvent::History(RealtimeHistoryEvent::Recorded(receipt)) => {
            assert!(receipt.history_id.starts_with("hist-"));
            assert_eq!(receipt.history_revision, 0);
        }
        other => panic!("expected history.recorded, got {other:?}"),
    }

    let history = DaemonHistoryStore::open(&openasr_home)
        .list()
        .expect("history list");
    assert_eq!(history.len(), 1);
    let record = &history[0];
    assert_eq!(record.kind, DaemonHistoryKind::Live);
    assert_eq!(record.model, "whisper-large-v3-turbo");
    assert_eq!(record.preview, "native final");
    assert_eq!(record.duration_seconds, Some(0.02));
    let detail = DaemonHistoryStore::open(&openasr_home)
        .get(&record.id)
        .expect("history detail")
        .expect("history detail exists");
    assert_eq!(detail.text, "native final");
}

#[tokio::test]
async fn websocket_session_emits_capabilities_before_start_with_monotonic_sequence() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    session.emit_capabilities().await.unwrap();
    session
        .handle_text(r#"{"type":"session.start","session":{"model":"whisper-large-v3-turbo"}}"#)
        .await
        .unwrap();

    let mut events = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        events.push(event);
    }

    assert_eq!(
        events
            .iter()
            .map(|event| event.event_type)
            .collect::<Vec<_>>(),
        vec![
            "session.capabilities",
            "session.created",
            "session.configured",
            "audio.input.started"
        ]
    );
    assert_eq!(
        events.iter().map(|event| event.seq).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    match &events[0].event {
        RealtimeEvent::Lifecycle(RealtimeLifecycleEvent::SessionCapabilities(event)) => {
            assert!(event.capabilities.supports_realtime_sessions);
            assert!(event.capabilities.supports_punctuation_control);
            assert!(!event.capabilities.diarization.supported);
            assert_eq!(
                event.capabilities.diarization.reason,
                Some(REALTIME_VOICE_ID_UNSUPPORTED_REASON)
            );
            // Default runtime (mock backend, no model pack) is
            // file-per-utterance fallback, never frame-sync.
            assert!(!event.capabilities.frame_sync_partials);
            assert_eq!(event.frame_duration_ms, DEFAULT_FRAME_DURATION_MS);
            assert_eq!(event.frame_byte_len, 640);
            assert_eq!(event.max_message_bytes, MAX_WS_MESSAGE_BYTES);
        }
        other => panic!("expected session.capabilities event, got {other:?}"),
    }
}

#[tokio::test]
async fn session_capabilities_event_reports_frame_sync_only_for_xasr_zipformer() {
    let temp = tempfile::tempdir().unwrap();

    let xasr_path = temp.path().join("xasr-zipformer-capability-test.oasr");
    write_xasr_streaming_fixture_pack(&xasr_path, "xasr-zipformer-capability-test");
    let xasr_runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(xasr_path).into(),
    };
    let (xasr_event_sender, mut xasr_event_receiver) = mpsc::channel(8);
    let mut xasr_session = WsSession::new(xasr_runtime, test_distribution(), xasr_event_sender);
    xasr_session.emit_capabilities().await.unwrap();
    match xasr_event_receiver.recv().await.unwrap().event {
        RealtimeEvent::Lifecycle(RealtimeLifecycleEvent::SessionCapabilities(event)) => {
            assert!(event.capabilities.is_true_streaming);
            assert!(event.capabilities.frame_sync_partials);
        }
        other => panic!("expected session.capabilities event, got {other:?}"),
    }

    let qwen_path = temp.path().join("qwen-capability-test.oasr");
    write_qwen_streaming_fixture_pack(&qwen_path, "qwen-capability-test");
    let qwen_runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(qwen_path).into(),
    };
    let (qwen_event_sender, mut qwen_event_receiver) = mpsc::channel(8);
    let mut qwen_session = WsSession::new(qwen_runtime, test_distribution(), qwen_event_sender);
    qwen_session.emit_capabilities().await.unwrap();
    match qwen_event_receiver.recv().await.unwrap().event {
        RealtimeEvent::Lifecycle(RealtimeLifecycleEvent::SessionCapabilities(event)) => {
            // Qwen also runs a native true-streaming session, but through the
            // buffered re-decode driver -- it must not claim frame-sync partials.
            assert!(event.capabilities.is_true_streaming);
            assert!(!event.capabilities.frame_sync_partials);
        }
        other => panic!("expected session.capabilities event, got {other:?}"),
    }
}

#[test]
fn wav_writer_sets_header_and_data() {
    let mut bytes = Vec::new();
    write_pcm16_mono_16khz_wav(&mut bytes, &[1, -2]).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 1);
    assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1);
    assert_eq!(
        u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
        16_000
    );
    assert_eq!(u16::from_le_bytes([bytes[34], bytes[35]]), 16);
    assert_eq!(
        u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]),
        4
    );
    assert_eq!(i16::from_le_bytes([bytes[44], bytes[45]]), 1);
    assert_eq!(i16::from_le_bytes([bytes[46], bytes[47]]), -2);
}

#[test]
fn temp_wav_is_removed_after_drop() {
    let utterance = BufferedUtterance {
        utterance_id: TranscriptUtteranceId("utt_1".to_string()),
        start_ms: 0,
        end_ms: 20,
        frames: vec![frame(1, 0, 1000)],
        reason: RealtimeUtteranceEndReason::VadStop,
    };
    let file = write_temp_utterance_wav(&utterance).unwrap();
    let path = file.path().to_path_buf();
    assert!(path.exists());
    drop(file);
    assert!(!path.exists());
}

#[test]
fn fallback_diarization_samples_trim_vad_preroll_and_hangover() {
    let utterance = BufferedUtterance {
        utterance_id: TranscriptUtteranceId("utt_1".to_string()),
        start_ms: 40,
        end_ms: 80,
        frames: vec![
            frame(1, 0, 1000),
            frame(2, 20, 2000),
            frame(3, 40, 3000),
            frame(4, 60, 4000),
            frame(5, 80, 5000),
        ],
        reason: RealtimeUtteranceEndReason::VadStop,
    };

    let samples = utterance_speech_samples_f32(&utterance);

    assert_eq!(samples.len(), 640);
    assert!(
        samples[..320]
            .iter()
            .all(|sample| (*sample - pcm16_sample_to_f32(3000)).abs() < f32::EPSILON)
    );
    assert!(
        samples[320..]
            .iter()
            .all(|sample| (*sample - pcm16_sample_to_f32(4000)).abs() < f32::EPSILON)
    );
}

#[tokio::test]
async fn finish_discards_later_backend_finals_after_backend_error() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    session.pending_backend_jobs = 2;

    let (result_sender, result_receiver) = mpsc::channel(2);
    session.backend_results = Some(result_receiver);
    result_sender
        .send(BackendResult::Error(ApiError::Backend(
            openasr_core::BackendError::NativeFailClosed {
                reason: "backend failed".to_string(),
            },
        )))
        .await
        .unwrap();
    result_sender
        .send(BackendResult::Final(BackendSuccess {
            utterance_id: TranscriptUtteranceId("utt_2".to_string()),
            start_ms: 0,
            end_ms: 20,
            segment_id: TranscriptSegmentId("seg_2".to_string()),
            text: "must not be emitted".to_string(),
            language: None,
            words: Vec::new(),
        }))
        .await
        .unwrap();
    drop(result_sender);

    assert!(session.finish("client_closed", true).await.is_err());
    assert_eq!(session.pending_backend_jobs, 0);
    assert!(session.backend_cancelled.load(Ordering::Relaxed));

    let mut event_types = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        event_types.push(event.event_type);
    }
    assert_eq!(
        event_types,
        vec!["error", "audio.input.stopped", "session.closed"]
    );
}

#[tokio::test]
async fn finish_remembers_backend_error_seen_before_shutdown() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    session.pending_backend_jobs = 1;

    assert!(
        session
            .apply_backend_result(BackendResult::Error(ApiError::Backend(
                openasr_core::BackendError::NativeFailClosed {
                    reason: "backend failed".to_string(),
                }
            )))
            .await
            .is_err()
    );
    assert!(session.backend_failed);
    assert!(session.backend_cancelled.load(Ordering::Relaxed));
    session.pending_backend_jobs = 1;
    session.carry = vec![0];

    let (result_sender, result_receiver) = mpsc::channel(1);
    session.backend_results = Some(result_receiver);
    result_sender
        .send(BackendResult::Final(BackendSuccess {
            utterance_id: TranscriptUtteranceId("utt_2".to_string()),
            start_ms: 0,
            end_ms: 20,
            segment_id: TranscriptSegmentId("seg_2".to_string()),
            text: "must not be emitted".to_string(),
            language: None,
            words: Vec::new(),
        }))
        .await
        .unwrap();
    drop(result_sender);

    assert!(session.finish("transport_closed", true).await.is_err());
    let mut event_types = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        event_types.push(event.event_type);
    }
    assert_eq!(
        event_types,
        vec!["error", "audio.input.stopped", "session.closed"]
    );
}

#[tokio::test]
async fn fallback_capacity_rejection_is_backend_not_ready_and_recoverable() {
    let temp = tempfile::tempdir().unwrap();
    let model_id = "xasr-fallback-capacity";
    let pack_path = temp.path().join("xasr-fallback-capacity.oasr");
    write_xasr_streaming_fixture_pack(&pack_path, model_id);
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::new(NonZeroUsize::new(1).unwrap()),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let occupied_route = crate::routes::transcription::resolve_execution_route_for_target(None)
        .expect("fixture route resolve must succeed")
        .or_else(|| {
            // CPU-only hosts still need a concrete isolation key that matches
            // the Auto resolve path used by the fallback backend job.
            Some(openasr_core::ResolvedExecutionRoute::cpu())
        });
    let occupied_slot = runtime
        .acquire_native_execution(&format!("native:{model_id}"), occupied_route.as_ref())
        .expect("fixture runtime must admit the occupied native session");
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(runtime, test_distribution(), event_sender);
    let session_id = session.session_id.0.clone();
    session.controller = Some(started_controller(&session_id, model_id));
    session.spawn_backend_worker();

    session
        .queue_utterance(BufferedUtterance {
            utterance_id: TranscriptUtteranceId("utt_fallback_capacity".to_string()),
            start_ms: 0,
            end_ms: 20,
            frames: vec![frame(1, 0, 1000)],
            reason: RealtimeUtteranceEndReason::VadStop,
        })
        .await
        .expect("fallback job submission must succeed before backend admission");
    assert_eq!(session.pending_backend_jobs, 1);

    let result = tokio::time::timeout(Duration::from_secs(1), session.recv_backend_result())
        .await
        .expect("realtime worker must report the capacity rejection")
        .expect("realtime worker result channel must remain open");
    assert!(matches!(
        result,
        BackendResult::Error(ApiError::ModelSessionCapacity(_))
    ));
    assert!(
        session.apply_backend_result(result).await.is_ok(),
        "capacity exhaustion must not fail the realtime fallback session"
    );
    assert_eq!(session.pending_backend_jobs, 0);
    assert!(!session.backend_failed);
    assert!(!session.backend_cancelled.load(Ordering::Relaxed));
    assert!(!session.closed);

    let event = event_receiver
        .recv()
        .await
        .expect("capacity exhaustion must emit a realtime error event");
    assert_eq!(event.event_type, "error");
    assert!(matches!(
        event.event,
        RealtimeEvent::Error(RealtimeErrorEvent {
            code: RealtimeErrorCode::BackendNotReady,
            recoverable: true,
            ..
        })
    ));
    drop(occupied_slot);
}

#[test]
fn dropping_unparked_session_cancels_inflight_auxiliary_work() {
    let (sender, _receiver) = mpsc::channel(8);
    let session = WsSession::new(ServerRuntime::default(), test_distribution(), sender);
    let control = Arc::clone(&session.backend_control);
    drop(session);
    assert!(
        control.is_canceled(),
        "dropping an active connection must cancel its outstanding auxiliary work"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn boot_warmup_shutdown_interrupts_a_stalled_native_reply() {
    let (lifetime, serve_guard) = tokio::sync::watch::channel(());
    let mut supervisor = NativeExecutionSupervisor::default();
    let policy = supervisor.remote_policy().clone();
    supervisor.boot_lifetime = Some(lifetime);
    let (started, entered) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let resource = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&resource);
    let session = Box::new(GatedWarmNativeSession {
        inner: Box::new(ShutdownNativeSession {
            inner: TestServerNativeSession::new("stalled-boot"),
            _resource: resource,
        }),
        warm_started: started,
        warm_release: Arc::new(Mutex::new(gate)),
    });
    // Mirror the blocking activation bridge. The device call cannot finish
    // until the test opens its gate, even after the listener has gone away.
    let key = test_native_streaming_worker_key("stalled-boot");
    let mut boot = tokio::task::spawn_blocking(move || {
        tokio::runtime::Handle::current()
            .block_on(attach_and_run_boot_warmup(key, session, supervisor))
    });
    entered
        .recv_timeout(Duration::from_secs(2))
        .expect("entered Warm");
    drop(serve_guard);
    let outcome = tokio::time::timeout(Duration::from_secs(1), &mut boot).await;
    // Always release the device before asserting, including on regression.
    release.send(()).expect("release the stalled native call");
    let result = outcome
        .expect("shutdown must interrupt the reply wait")
        .unwrap();
    assert!(
        result.is_err(),
        "interrupted warmup must not attest the model"
    );
    drop(policy);
    assert!(weak.upgrade().is_none(), "shutdown must drain the session");
}

#[tokio::test]
async fn runtime_shutdown_drops_boot_warmup_resources_before_returning() {
    let runtime = ServerRuntime::default();
    let resource = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&resource);
    let session = Box::new(ShutdownNativeSession {
        inner: TestServerNativeSession::new("boot-at-shutdown"),
        _resource: resource,
    });
    let key = test_native_streaming_worker_key("boot-at-shutdown");
    attach_and_run_boot_warmup(key, session, runtime.native_execution.clone())
        .await
        .expect("boot warmup must succeed");
    drop(runtime);
    assert!(
        weak.upgrade().is_none(),
        "shutdown must await destruction of the warmup session"
    );
}

#[test]
fn runtime_shutdown_drops_active_native_resources_before_returning() {
    let executor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let resource = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&resource);
    let temp = tempfile::tempdir().unwrap();
    let control = executor.block_on(async move {
        let (sender, _receiver) = mpsc::channel(8);
        let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), sender);
        session.controller = Some(started_controller("active-at-shutdown", "test-model"));
        session.native_streaming = Some(
            NativeStreamingDecodeWorker::attach(
                NativeStreamingWorkerKey::new(
                    temp.path().join("active-shutdown.oasr"),
                    openasr_core::NativeAsrHardwareTarget::Cpu,
                    None,
                ),
                Box::new(ShutdownNativeSession {
                    inner: TestServerNativeSession::new(session.session_id.0.clone()),
                    _resource: resource,
                }),
            )
            .await
            .unwrap(),
        );
        let control = Arc::clone(&session.backend_control);
        tokio::spawn(async move {
            let _active_session = session;
            std::future::pending::<()>().await;
        });
        tokio::task::yield_now().await;
        control
    });
    assert!(weak.upgrade().is_some());
    assert!(!control.is_canceled());
    drop(executor);
    assert!(
        weak.upgrade().is_none(),
        "shutdown must await destruction of the active native session"
    );
    assert!(control.is_canceled());
}

#[test]
fn runtime_shutdown_drops_parked_native_resources_before_grace_expires() {
    let executor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let resource = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&resource);
    let temp = tempfile::tempdir().unwrap();
    let control = executor.block_on(async move {
        let (sender, _receiver) = mpsc::channel(8);
        let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), sender);
        session.controller = Some(started_controller("parked-at-shutdown", "test-model"));
        session.native_streaming = Some(
            NativeStreamingDecodeWorker::attach(
                NativeStreamingWorkerKey::new(
                    temp.path().join("shutdown.oasr"),
                    openasr_core::NativeAsrHardwareTarget::Cpu,
                    None,
                ),
                Box::new(ShutdownNativeSession {
                    inner: TestServerNativeSession::new(session.session_id.0.clone()),
                    _resource: resource,
                }),
            )
            .await
            .unwrap(),
        );
        let control = Arc::clone(&session.backend_control);
        session.finish("transport_closed", true).await.unwrap();
        control
    });
    assert!(
        weak.upgrade().is_some(),
        "the reconnect window owns native resources"
    );
    assert!(!control.is_canceled());
    drop(executor); // Cancels the expiry task before its 30-second sleep completes.
    assert!(
        weak.upgrade().is_none(),
        "shutdown must release native resources"
    );
    assert!(control.is_canceled());
}

#[test]
fn expired_held_native_session_waits_for_resource_drop_before_policy_shutdown() {
    let executor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let resource = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&resource);
    let temp = tempfile::tempdir().unwrap();
    let control = executor.block_on(async move {
        let runtime = ServerRuntime::default();
        let policy = runtime.native_execution.remote_policy().clone();
        let (sender, _receiver) = mpsc::channel(8);
        let mut session = WsSession::new(runtime, test_distribution(), sender);
        session.controller = Some(started_controller("expired-native", "test-model"));
        session.native_streaming = Some(
            NativeStreamingDecodeWorker::attach(
                NativeStreamingWorkerKey::new(
                    temp.path().join("expired.oasr"),
                    openasr_core::NativeAsrHardwareTarget::Cpu,
                    None,
                ),
                Box::new(ShutdownNativeSession {
                    inner: TestServerNativeSession::new(session.session_id.0.clone()),
                    _resource: resource,
                }),
            )
            .await
            .unwrap(),
        );
        let control = Arc::clone(&session.backend_control);
        let session_id = session.session_id.0.clone();
        session.finish("transport_closed", true).await.unwrap();

        let expired =
            policy.expire_held_realtime(std::time::SystemTime::now() + Duration::from_secs(31));
        assert_eq!(expired.len(), 1, "the parked native session must expire");
        assert!(control.is_canceled(), "expiry must cancel the held session");
        assert_eq!(expired[0].0, session_id);
        control
    });
    drop(executor);
    assert!(
        weak.upgrade().is_none(),
        "the final policy owner must wait for the native session resource to drop"
    );
    assert!(control.is_canceled());
}

#[tokio::test]
async fn held_realtime_resume_restores_all_native_session_resources() {
    static EMBEDDER: FixedSpeakerEmbedder = FixedSpeakerEmbedder;
    let temp = tempfile::tempdir().unwrap();
    let runtime = ServerRuntime::default();
    let (sender, _receiver) = mpsc::channel(8);
    let mut parked = WsSession::new(runtime.clone(), test_distribution(), sender);
    parked
        .handle_text(r#"{"type":"audio.input.configure","frame_duration_ms":30}"#)
        .await
        .unwrap();
    parked.carry = vec![0; parked.frame_byte_len];
    let previous = parked.next_buffered_frame().await.unwrap().unwrap();
    parked.controller = Some(started_controller(
        &parked.session_id.0,
        "whisper-large-v3-turbo",
    ));
    parked.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));
    parked.native_speaker_change_detector = Some(
        openasr_core::diarize::streaming::StreamingSpeakerChangeDetector::with_embedder(
            &EMBEDDER, 16_000,
        ),
    );
    parked.native_streaming = Some(
        NativeStreamingDecodeWorker::attach(
            NativeStreamingWorkerKey::new(
                temp.path().join("resume.oasr"),
                openasr_core::NativeAsrHardwareTarget::Cpu,
                None,
            ),
            Box::new(TestServerNativeSession::new(parked.session_id.0.clone())),
        )
        .await
        .unwrap(),
    );
    let session_id = parked.session_id.0.clone();
    let control = Arc::clone(&parked.backend_control);
    let cancel_requested = Arc::clone(
        &parked
            .native_streaming
            .as_ref()
            .expect("native worker")
            .token
            .cancel_requested,
    );

    parked.finish("transport_closed", true).await.unwrap();
    assert!(parked.native_streaming.is_none());
    assert!(parked.controller.is_none());
    assert!(parked.streaming_diarizer.is_none());
    assert!(parked.native_speaker_change_detector.is_none());

    let (sender, mut receiver) = mpsc::channel(8);
    let mut resumed = WsSession::new(runtime, test_distribution(), sender);
    resumed
        .start_session(StartSession {
            session_id: Some(session_id),
            ..StartSession::default()
        })
        .await
        .expect("the held session must resume");
    resumed.carry = vec![0; 960];
    let next = resumed.next_buffered_frame().await.unwrap().unwrap();
    assert_eq!(next.seq, previous.seq + 1);
    assert_eq!(next.start_ms, previous.end_ms());
    assert_eq!(next.duration_ms().unwrap(), 30);
    assert!(resumed.native_streaming.is_some());
    assert!(resumed.controller.is_some());
    assert!(resumed.streaming_diarizer.is_some());
    assert!(resumed.native_speaker_change_detector.is_some());
    assert!(!control.is_canceled());
    assert!(!cancel_requested.load(Ordering::Acquire));
    assert_eq!(
        receiver.recv().await.unwrap().event_type,
        "audio.input.started"
    );

    assert!(resumed.cancel("client_cancelled").await.is_err());
    assert!(resumed.closed);
    assert!(resumed.native_streaming.is_none());
    assert!(cancel_requested.load(Ordering::Acquire));
}

#[test]
fn native_streaming_completion_deadline_requires_guard_drop() {
    let (completion, guard) = NativeStreamingCompletion::new();
    assert!(
        !completion.wait_until(Instant::now()),
        "an undropped completion guard must not report completion after its deadline"
    );
    drop(guard);
    assert!(
        completion.wait_until(Instant::now()),
        "dropping the completion guard must make completion immediately observable"
    );
}

#[tokio::test]
async fn finish_transport_closed_holds_session_for_reconnect_grace() {
    let _openasr_device = isolate_openasr_device();
    let runtime = ServerRuntime::default();
    runtime
        .native_execution
        .remote_policy()
        .set_reconnect_grace(Duration::from_secs(30));
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(runtime.clone(), test_distribution(), event_sender);
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    session.spawn_backend_worker();
    session.pending_backend_jobs = 1;
    let session_id = session.session_id.0.clone();
    let control = Arc::clone(&session.backend_control);

    tokio::time::timeout(
        Duration::from_millis(100),
        session.finish("transport_closed", true),
    )
    .await
    .expect("transport close should not wait for backend results")
    .unwrap();
    assert!(
        runtime.native_execution.remote_policy().has_held_realtime(),
        "a dropped WS must keep the server task for the reconnect window"
    );
    assert!(!control.is_canceled());
    assert!(!session.backend_cancelled.load(Ordering::Relaxed));

    let (event_sender2, mut event_receiver2) = mpsc::channel(8);
    let mut resumed = WsSession::new(runtime.clone(), test_distribution(), event_sender2);
    resumed
        .start_session(StartSession {
            session_id: Some(session_id),
            ..StartSession::default()
        })
        .await
        .expect("client rebind must resume the held session");
    assert!(!runtime.native_execution.remote_policy().has_held_realtime());
    assert!(!control.is_canceled());
    assert!(
        resumed.controller.is_some(),
        "resume must restore the running controller"
    );
    let started = event_receiver2
        .recv()
        .await
        .expect("resume handshake event");
    assert_eq!(
        started.event_type, "audio.input.started",
        "a resumed Running session must emit audio.input.started so the client handshake can complete"
    );
}

#[tokio::test]
async fn held_realtime_resume_rejects_a_different_device() {
    let _openasr_device = isolate_openasr_device();
    let runtime = ServerRuntime::default();
    runtime
        .native_execution
        .remote_policy()
        .set_reconnect_grace(Duration::from_secs(30));
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new_with_remote_identity(
        runtime.clone(),
        test_distribution(),
        event_sender,
        false,
        Some("device-a".to_string()),
        false,
        true,
    );
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    let session_id = session.session_id.0.clone();
    session.finish("transport_closed", true).await.unwrap();
    assert!(runtime.native_execution.remote_policy().has_held_realtime());

    let (event_sender2, mut event_receiver2) = mpsc::channel(8);
    let mut other = WsSession::new_with_remote_identity(
        runtime.clone(),
        test_distribution(),
        event_sender2,
        false,
        Some("device-b".to_string()),
        false,
        true,
    );
    assert!(
        other
            .start_session(StartSession {
                session_id: Some(session_id.clone()),
                ..StartSession::default()
            })
            .await
            .is_err()
    );
    let denied = event_receiver2.recv().await.expect("deny event");
    assert_eq!(denied.event_type, "error");
    assert!(runtime.native_execution.remote_policy().has_held_realtime());

    let (event_sender3, _event_receiver3) = mpsc::channel(8);
    let mut owner = WsSession::new_with_remote_identity(
        runtime.clone(),
        test_distribution(),
        event_sender3,
        false,
        Some("device-a".to_string()),
        false,
        true,
    );
    owner
        .start_session(StartSession {
            session_id: Some(session_id),
            ..StartSession::default()
        })
        .await
        .expect("the owning device must resume its held session");
    assert!(!runtime.native_execution.remote_policy().has_held_realtime());
}

#[tokio::test]
async fn held_realtime_session_cancels_after_reconnect_grace() {
    let runtime = ServerRuntime::default();
    runtime
        .native_execution
        .remote_policy()
        .set_reconnect_grace(Duration::from_millis(20));
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(runtime.clone(), test_distribution(), event_sender);
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    let control = Arc::clone(&session.backend_control);
    session.finish("transport_closed", true).await.unwrap();
    assert!(runtime.native_execution.remote_policy().has_held_realtime());
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        control.is_canceled(),
        "the server task must cancel once the reconnect window expires"
    );
    assert!(!runtime.native_execution.remote_policy().has_held_realtime());
}

#[tokio::test]
async fn session_start_rejects_realtime_hotwords_instead_of_ignoring_them() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    assert!(
        session
            .start_session(StartSession {
                model: Some("whisper-large-v3-turbo".to_string()),
                hotwords: Some(vec!["OpenASR".to_string()]),
                ..StartSession::default()
            })
            .await
            .is_err()
    );

    let event = event_receiver.recv().await.unwrap();
    assert_eq!(event.event_type, "error");
    assert!(matches!(
        event.event,
        RealtimeEvent::Error(RealtimeErrorEvent {
            code: RealtimeErrorCode::StartupConfigError,
            ..
        })
    ));
}

#[tokio::test]
async fn session_start_rejects_xasr_hotwords_from_active_native_capabilities() {
    let _openasr_device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let model_id = "xasr-zipformer-test";
    let pack_path = temp.path().join("xasr-zipformer-test.oasr");
    write_xasr_streaming_fixture_pack(&pack_path, model_id);
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(runtime, test_distribution(), event_sender);

    assert!(
        session
            .start_session(StartSession {
                model: Some(model_id.to_string()),
                hotwords: Some(vec!["OpenASR".to_string()]),
                partial_results: Some(true),
                ..StartSession::default()
            })
            .await
            .is_err()
    );

    let event = event_receiver.recv().await.unwrap();
    assert_eq!(event.event_type, "error");
    match event.event {
        RealtimeEvent::Error(RealtimeErrorEvent {
            code: RealtimeErrorCode::StartupConfigError,
            message,
            recoverable: false,
        }) => {
            assert!(message.contains("xasr-zipformer"), "{message}");
            assert!(message.contains("silently ignoring hotwords"), "{message}");
        }
        other => panic!("expected startup_config_error event, got {other:?}"),
    }
}

#[tokio::test]
async fn session_start_accepts_hotwords_for_supporting_native_model() {
    let _openasr_device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let model_id = "moonshine-hotword-test";
    let pack_path = temp.path().join("moonshine-hotword-test.oasr");
    write_moonshine_streaming_fixture_pack(&pack_path, model_id);
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(runtime, test_distribution(), event_sender);
    session.test_native_streaming_session_factory = Some(ready_native_lifecycle_session_factory(
        session.session_id.clone(),
        model_id,
        true,
        false,
        false,
    ));

    session
        .start_session(StartSession {
            model: Some(model_id.to_string()),
            phrase_bias: Some(ClientPhraseBias {
                phrases: vec!["OpenASR".to_string()],
                boost: Some(3.0),
            }),
            partial_results: Some(true),
            ..StartSession::default()
        })
        .await
        .expect("moonshine phrase bias should pass session.start capability gate");

    let phrase_bias = session.phrase_bias.as_ref().expect("phrase bias retained");
    assert_eq!(phrase_bias.entries()[0].phrase(), "OpenASR");
    assert_eq!(phrase_bias.entries()[0].boost(), 3.0);
    assert!(session.native_streaming.is_some());
    let _ = session.finish("test_complete", true).await;
}

#[tokio::test]
async fn ws_native_alias_admission_requires_the_bound_quant() {
    let _openasr_device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let pack = temp.path().join("moonshine-tiny.oasr");
    write_moonshine_streaming_fixture_pack(&pack, "moonshine-tiny");
    let distribution = DistributionContext::new(
        crate::tests::signed_native_alias_test_distribution(temp.path(), &pack),
    );
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack).into(),
    };
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(runtime, distribution, event_sender);
    let refused = session
        .start_session(StartSession {
            model: Some("server-verified-alias:q4".to_owned()),
            ..StartSession::default()
        })
        .await;
    assert!(refused.is_err());
    let event = event_receiver.recv().await.unwrap();
    match event.event {
        RealtimeEvent::Error(error) => {
            assert_eq!(error.code, RealtimeErrorCode::StartupConfigError);
            assert!(
                error
                    .message
                    .contains("does not match server native local runtime source id")
            );
        }
        other => panic!("expected native model mismatch, got {other:?}"),
    }

    session.test_native_streaming_session_factory = Some(ready_native_lifecycle_session_factory(
        session.session_id.clone(),
        "moonshine-tiny:q8_0",
        true,
        false,
        false,
    ));
    session
        .start_session(StartSession {
            model: Some("server-verified-alias:q8".to_owned()),
            partial_results: Some(true),
            ..StartSession::default()
        })
        .await
        .expect("signed alias must bind the served Q8 pack");
    assert!(session.native_streaming.is_some());
    let _ = session.finish("test_complete", true).await;
}

#[tokio::test]
async fn local_native_streaming_session_rejects_enrolled_voice_id() {
    let _openasr_device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let model_id = "qwen3-asr-0.6b";
    let pack_path = temp.path().join("qwen3-asr-0.6b.oasr");
    write_qwen_streaming_fixture_pack(&pack_path, model_id);
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: crate::NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path).into(),
    };
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(runtime, test_distribution(), event_sender);

    let result = session
        .start_session(StartSession {
            model: Some(model_id.to_string()),
            partial_results: Some(true),
            voice_id: Some(true),
            ..StartSession::default()
        })
        .await;
    assert!(result.is_err());
    assert!(session.streaming_diarizer.is_none());
    assert!(session.native_speaker_change_detector.is_none());
    let event = event_receiver.recv().await.unwrap();
    match &event.event {
        RealtimeEvent::Error(RealtimeErrorEvent { code, message, .. }) => {
            assert_eq!(*code, RealtimeErrorCode::StartupConfigError);
            assert_eq!(message, REALTIME_VOICE_ID_UNSUPPORTED_REASON);
        }
        other => panic!("expected startup config error, got {other:?}"),
    }
}

#[tokio::test]
async fn remote_compute_session_allows_anonymous_diarize_without_voice_id() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new_with_history(
        ServerRuntime::default(),
        test_distribution(),
        event_sender,
        false,
    );

    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            diarize: Some(true),
            voice_id: Some(false),
            ..StartSession::default()
        })
        .await
        .expect("anonymous speaker separation must not be rejected as Voice ID");
    assert!(
        session.streaming_diarizer.is_some(),
        "diarize=true must construct the anonymous streaming diarizer"
    );
    let samples = vec![0.2_f32; 16_000 * 3];
    let assignment = session
        .streaming_diarizer
        .as_mut()
        .expect("anonymous diarizer")
        .assign(&samples, 16_000)
        .expect("anonymous diarizer must label SPEAKER_00");
    assert_eq!(assignment.speaker_label, "SPEAKER_00");
    let mut saw_configured = false;
    while let Ok(event) = event_receiver.try_recv() {
        assert_ne!(event.event_type, "error");
        if let RealtimeEvent::Lifecycle(RealtimeLifecycleEvent::SessionConfigured(configured)) =
            &event.event
        {
            assert!(
                configured.diarize,
                "anonymous diarize must be recorded on session.configured"
            );
            saw_configured = true;
        }
    }
    assert!(saw_configured);
}

#[tokio::test]
async fn session_start_without_diarize_keeps_sessions_anonymous() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            ..StartSession::default()
        })
        .await
        .unwrap();

    assert!(session.streaming_diarizer.is_none());
    let mut saw_configured = false;
    while let Ok(event) = event_receiver.try_recv() {
        if let RealtimeEvent::Lifecycle(RealtimeLifecycleEvent::SessionConfigured(configured)) =
            &event.event
        {
            assert!(!configured.diarize);
            saw_configured = true;
        }
    }
    assert!(saw_configured);
}

#[tokio::test]
async fn session_start_uses_request_inference_threads() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            inference_threads: Some(6),
            ..StartSession::default()
        })
        .await
        .unwrap();

    assert_eq!(session.inference_threads, Some(6));
}

#[tokio::test]
async fn session_start_uses_request_execution_target() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            execution_target: Some(openasr_core::ExecutionTarget::Cpu),
            ..StartSession::default()
        })
        .await
        .unwrap();

    assert_eq!(
        session.execution_target,
        Some(openasr_core::ExecutionTarget::Cpu)
    );
}

#[tokio::test]
async fn supervised_cpu_rescue_overrides_file_and_live_requests_without_saving_a_preference() {
    use openasr_core::backend_distribution::{DaemonRecovery, SERVER_INSTANCE_TOKEN_ENV};
    use openasr_core::{ExecutionTarget, TranscriptionRequest};
    let _device = crate::OpenasrDeviceEnvGuard::set("accelerated");
    let _instance = EnvVarGuard::set(SERVER_INSTANCE_TOKEN_ENV, "test");
    let launch = DaemonRecovery::launch_environment(true);
    let setting = |name: &str| {
        launch
            .iter()
            .find(|(key, _)| key == name)
            .expect("CPU rescue setting")
            .1
            .as_str()
    };
    assert_eq!(setting("OPENASR_GGML_BACKEND"), "cpu");
    let _cpu = EnvVarGuard::set("OPENASR_GGML_BACKEND", setting("OPENASR_GGML_BACKEND"));
    #[cfg(target_os = "macos")]
    let _metal = EnvVarGuard::set("GGML_METAL_DEVICES", setting("GGML_METAL_DEVICES"));
    assert_eq!(
        crate::resolve_serve_execution_target(None).unwrap(),
        ExecutionTarget::Cpu
    );
    let mut request = TranscriptionRequest::new("sample.wav", "whisper-small")
        .with_execution_target(Some(ExecutionTarget::Accelerated));
    crate::apply_transcription_preferences(&mut request, None).unwrap();
    assert_eq!(request.execution_target, Some(ExecutionTarget::Cpu));
    let (sender, _receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), sender);
    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            execution_target: Some(ExecutionTarget::Accelerated),
            ..StartSession::default()
        })
        .await
        .unwrap();
    assert_eq!(session.execution_target, Some(ExecutionTarget::Cpu));
}

#[tokio::test]
async fn session_start_request_execution_target_wins_over_openasr_device() {
    let _guard = crate::OpenasrDeviceEnvGuard::set("vulkan:amd-radeon-rx-7900-xtx");
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            execution_target: Some(openasr_core::ExecutionTarget::Cpu),
            ..StartSession::default()
        })
        .await
        .unwrap();

    assert_eq!(
        session.execution_target,
        Some(openasr_core::ExecutionTarget::Cpu)
    );
}

#[tokio::test]
async fn session_start_request_execution_target_wins_over_invalid_openasr_device() {
    let _guard = crate::OpenasrDeviceEnvGuard::set("not a device");
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            execution_target: Some(openasr_core::ExecutionTarget::Cpu),
            ..StartSession::default()
        })
        .await
        .unwrap();

    assert_eq!(
        session.execution_target,
        Some(openasr_core::ExecutionTarget::Cpu)
    );
}

#[test]
fn realtime_preference_reads_openasr_device_without_config() {
    let _guard = crate::OpenasrDeviceEnvGuard::set("vulkan:amd-radeon-rx-7900-xtx");
    let home = tempfile::tempdir().unwrap();
    assert_eq!(
        realtime_execution_target_preference(home.path()).unwrap(),
        openasr_core::ExecutionTarget::Device("vulkan:amd-radeon-rx-7900-xtx".to_string())
    );
}

#[test]
fn realtime_preference_rejects_invalid_openasr_device_without_config() {
    let _guard = crate::OpenasrDeviceEnvGuard::set("not a device");
    let home = tempfile::tempdir().unwrap();
    let error = realtime_execution_target_preference(home.path())
        .unwrap_err()
        .to_string();
    assert!(error.contains("Unsupported execution_target"), "{error}");
}

#[tokio::test]
async fn remote_compute_session_ignores_client_hardware_fields() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new_with_remote_identity(
        ServerRuntime::default(),
        test_distribution(),
        event_sender,
        false,
        Some("device-a".to_string()),
        false,
        true,
    );

    session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            inference_threads: Some(8),
            execution_target: Some(openasr_core::ExecutionTarget::Cpu),
            ..StartSession::default()
        })
        .await
        .unwrap();

    assert!(
        session.inference_threads.is_none(),
        "pairing-mode sockets must not honor client inference_threads"
    );
    assert_eq!(
        session.execution_target,
        Some(openasr_core::ExecutionTarget::Auto),
        "pairing-mode sockets must ignore client execution_target and use the operator preference"
    );
}

#[test]
fn realtime_session_ids_are_unguessable() {
    let first = next_session_id("rt_ws");
    let second = next_session_id("rt_ws");
    assert_ne!(first.0, second.0);
    assert!(first.0.starts_with("rt_ws_"));
    assert_eq!(first.0.len(), "rt_ws_".len() + 32);
    assert!(!first.0.contains("000001"));
}

#[tokio::test]
async fn session_start_rejects_invalid_inference_threads() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    assert!(
        session
            .start_session(StartSession {
                model: Some("whisper-large-v3-turbo".to_string()),
                inference_threads: Some(0),
                ..StartSession::default()
            })
            .await
            .is_err()
    );

    let event = event_receiver.recv().await.unwrap();
    assert_eq!(event.event_type, "error");
    match event.event {
        RealtimeEvent::Error(RealtimeErrorEvent {
            code: RealtimeErrorCode::StartupConfigError,
            message,
            recoverable: false,
        }) => {
            assert!(message.contains("inference_threads must be between 1 and 256"));
        }
        other => panic!("expected startup_config_error event, got {other:?}"),
    }
}

#[test]
fn true_streaming_sessions_use_native_for_live_and_dictation() {
    let capabilities = RealtimeBackendCapabilities::true_streaming_local();

    assert!(should_use_native_streaming_session(
        Some(DICTATION_SOURCE_NAME),
        capabilities
    ));
    assert!(should_use_native_streaming_session(
        Some("Live"),
        capabilities
    ));
    assert!(should_use_native_streaming_session(None, capabilities));
}

#[test]
fn file_per_utterance_fallback_is_mock_only_and_rejects_native_wiring_drift() {
    assert!(
        prepare_file_per_utterance_fallback_asr(openasr_core::BackendKind::Mock).is_ok(),
        "the allocation-free mock backend may become synchronously ready"
    );
    let error = prepare_file_per_utterance_fallback_asr(openasr_core::BackendKind::Native)
        .expect_err("native must never defer real model preparation to the first utterance");
    assert!(error.contains("true-streaming executor"));
    assert!(error.contains("before audio admission"));
}

#[test]
fn live_native_sessions_enable_effective_partials() {
    let capabilities = RealtimeBackendCapabilities::true_streaming_local();

    assert!(effective_session_partial_results(
        true,
        capabilities,
        should_use_native_streaming_session(Some(DICTATION_SOURCE_NAME), capabilities)
    ));
    assert!(effective_session_partial_results(
        true,
        capabilities,
        should_use_native_streaming_session(Some("Live"), capabilities)
    ));
}

#[tokio::test]
async fn dictation_finish_transcribes_low_energy_audio_without_vad_start() {
    let (event_sender, mut event_receiver) = mpsc::channel(64);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    start_energy_fallback_test_session(&mut session, DICTATION_SOURCE_NAME)
        .await
        .unwrap();

    for seq in 1..=50 {
        session
            .process_frame(frame(seq, (seq - 1) * 20, 200))
            .await
            .unwrap();
    }
    session
        .apply_backend_result(BackendResult::Final(BackendSuccess {
            utterance_id: TranscriptUtteranceId("utt_dictation_000001".to_string()),
            start_ms: 0,
            end_ms: 1_000,
            segment_id: TranscriptSegmentId("seg_dictation_000001".to_string()),
            text: "dictation fallback final".to_string(),
            language: None,
            words: Vec::new(),
        }))
        .await
        .unwrap();
    session.finish("client_closed", true).await.unwrap();

    let mut event_types = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        event_types.push(event.event_type);
    }
    assert!(!event_types.contains(&"vad.speech_started"));
    assert!(event_types.contains(&"transcript.final"));
    assert!(event_types.contains(&"session.closed"));
}

#[tokio::test]
async fn live_finish_does_not_force_transcribe_low_energy_audio_without_vad_start() {
    let (event_sender, mut event_receiver) = mpsc::channel(64);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    start_energy_fallback_test_session(&mut session, "Live")
        .await
        .unwrap();

    for seq in 1..=50 {
        session
            .process_frame(frame(seq, (seq - 1) * 20, 200))
            .await
            .unwrap();
    }
    session.finish("client_closed", true).await.unwrap();

    let mut event_types = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        event_types.push(event.event_type);
    }
    assert!(!event_types.contains(&"vad.speech_started"));
    assert!(!event_types.contains(&"transcript.final"));
    assert!(event_types.contains(&"session.closed"));
}

#[tokio::test]
async fn dictation_finish_does_not_force_transcribe_silence() {
    let (event_sender, mut event_receiver) = mpsc::channel(64);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    start_energy_fallback_test_session(&mut session, DICTATION_SOURCE_NAME)
        .await
        .unwrap();

    for seq in 1..=50 {
        session
            .process_frame(frame(seq, (seq - 1) * 20, 0))
            .await
            .unwrap();
    }
    session.finish("client_closed", true).await.unwrap();

    let mut event_types = Vec::new();
    while let Ok(event) = event_receiver.try_recv() {
        event_types.push(event.event_type);
    }
    assert!(!event_types.contains(&"vad.speech_started"));
    assert!(!event_types.contains(&"transcript.final"));
    assert!(event_types.contains(&"session.closed"));
}

#[tokio::test]
async fn finish_records_completed_websocket_session_history() {
    finish_websocket_with_history(false).await;
}

#[tokio::test]
async fn finish_completes_when_websocket_history_is_unavailable() {
    finish_websocket_with_history(true).await;
}

async fn finish_websocket_with_history(corrupt: bool) {
    let temp = tempfile::tempdir().unwrap();
    openasr_core::prepare_user_data(temp.path()).unwrap();
    let broken_db = temp.path().join("history/history.db");
    if corrupt {
        std::fs::write(&broken_db, b"not a database").unwrap();
    }
    let distribution = DistributionContext::new(crate::DistributionRuntime {
        openasr_home: Some(temp.path().to_path_buf()),
        catalog_url: None,
        catalog_local_override: None,
    });
    // auto_save only controls transcript-file exports; history recording is
    // governed by history_retention alone, so auto_save=false must still record.
    std::fs::write(
        temp.path().join("config.json"),
        serde_json::json!({
            "preferences": { "auto_save": false, "history_retention": "last5" }
        })
        .to_string(),
    )
    .unwrap();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), distribution, event_sender);
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    session.source_name = Some("Dictation".to_string());
    session.history_text = vec!["hello".to_string(), "world".to_string()];
    session.history_duration_ms = 1_240;

    session.finish("client_closed", true).await.unwrap();

    let events = collect_events(&mut event_receiver).await;
    if corrupt {
        assert!(
            events
                .iter()
                .any(|event| event.event_type == "session.closed")
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event.event_type, "error" | "history.recorded"))
        );
        assert_eq!(std::fs::read(broken_db).unwrap(), b"not a database");
        return;
    }
    let receipt_index = events
        .iter()
        .position(|event| event.event_type == "history.recorded")
        .expect("completed local history emits an identity receipt");
    let stopped_index = events
        .iter()
        .position(|event| event.event_type == "audio.input.stopped")
        .expect("session emits audio.input.stopped");
    let closed_index = events
        .iter()
        .position(|event| event.event_type == "session.closed")
        .expect("session emits session.closed");
    assert!(receipt_index < stopped_index && stopped_index < closed_index);
    match &events[receipt_index].event {
        RealtimeEvent::History(RealtimeHistoryEvent::Recorded(receipt)) => {
            assert!(receipt.history_id.starts_with("hist-"));
            assert_eq!(receipt.history_revision, 0);
        }
        other => panic!("expected history receipt, got {other:?}"),
    }

    let store = DaemonHistoryStore::open(temp.path());
    let entries = store.list().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].kind, DaemonHistoryKind::Live);
    assert_eq!(entries[0].source_name.as_deref(), Some("Dictation"));
    assert!((entries[0].duration_seconds.unwrap() - 1.24).abs() < f32::EPSILON);
    assert_eq!(entries[0].output_format, Some(ResponseFormat::Text));
    assert_eq!(entries[0].diarization_active, Some(false));
    assert_eq!(
        entries[0].provenance,
        Some(DaemonHistoryProvenance::Recorded)
    );
    let detail = store.get(&entries[0].id).unwrap().unwrap();
    assert_eq!(detail.text, "hello\nworld");
    assert_eq!(detail.entry.output_format, Some(ResponseFormat::Text));
    assert_eq!(detail.entry.diarization_active, Some(false));
    assert_eq!(
        detail.entry.provenance,
        Some(DaemonHistoryProvenance::Recorded)
    );
}

#[tokio::test]
async fn finish_skips_websocket_session_history_when_retention_off() {
    let temp = tempfile::tempdir().unwrap();
    openasr_core::prepare_user_data(temp.path()).unwrap();
    let distribution = DistributionContext::new(crate::DistributionRuntime {
        openasr_home: Some(temp.path().to_path_buf()),
        catalog_url: None,
        catalog_local_override: None,
    });
    // Even with auto_save enabled, "off" retention must skip the write:
    // history_retention is the only history switch.
    std::fs::write(
        temp.path().join("config.json"),
        serde_json::json!({
            "preferences": { "auto_save": true, "history_retention": "off" }
        })
        .to_string(),
    )
    .unwrap();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), distribution, event_sender);
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    session.source_name = Some("Dictation".to_string());
    session.history_text = vec!["hello".to_string()];
    session.history_duration_ms = 500;

    session.finish("client_closed", true).await.unwrap();

    assert!(
        collect_events(&mut event_receiver)
            .await
            .iter()
            .all(|event| event.event_type != "history.recorded")
    );

    let store = DaemonHistoryStore::open(temp.path());
    assert!(store.list().unwrap().is_empty());
}

#[tokio::test]
async fn remote_compute_websocket_session_does_not_record_server_history() {
    let temp = tempfile::tempdir().unwrap();
    openasr_core::prepare_user_data(temp.path()).unwrap();
    let distribution = DistributionContext::new(crate::DistributionRuntime {
        openasr_home: Some(temp.path().to_path_buf()),
        catalog_url: None,
        catalog_local_override: None,
    });
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session =
        WsSession::new_with_history(ServerRuntime::default(), distribution, event_sender, false);
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    session.source_name = Some("Dictation".to_string());
    session.history_text = vec!["remote".to_string(), "client".to_string()];
    session.history_duration_ms = 1_240;

    session.finish("client_closed", true).await.unwrap();

    assert!(
        collect_events(&mut event_receiver)
            .await
            .iter()
            .all(|event| event.event_type != "history.recorded")
    );

    let store = DaemonHistoryStore::open(temp.path());
    let entries = store.list().unwrap();
    assert!(entries.is_empty());
}

fn native_transcript_final_envelope(utterance: &str, seq: u64) -> RealtimeEventEnvelope {
    native_transcript_final_envelope_with_text(utterance, seq, "native final")
}

fn native_transcript_final_envelope_with_text(
    utterance: &str,
    seq: u64,
    text: &str,
) -> RealtimeEventEnvelope {
    let event = RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(
        openasr_core::RealtimeTranscriptFinal {
            utterance_id: TranscriptUtteranceId(utterance.to_string()),
            segment_id: TranscriptSegmentId(format!("{utterance}_seg_000001")),
            revision: 1,
            text: text.to_string(),
            start_ms: 0,
            end_ms: 100,
            is_final: true,
            words: Vec::new(),
            language: None,
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
        },
    ));
    RealtimeEventEnvelope {
        event_type: event.event_type(),
        session_id: RealtimeSessionId("rt_test".to_string()),
        event_id: openasr_core::RealtimeEventId(format!("evt_{seq:06}")),
        seq,
        created_at: timestamp_now(),
        trace_id: None,
        request_id: None,
        event,
    }
}

fn envelope_speaker(envelope: &RealtimeEventEnvelope) -> Option<String> {
    match &envelope.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(event)) => event.speaker.clone(),
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(event)) => event.speaker.clone(),
        _ => None,
    }
}

fn envelope_speaker_label(envelope: &RealtimeEventEnvelope) -> Option<String> {
    match &envelope.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(event)) => {
            event.speaker_label.clone()
        }
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Partial(event)) => {
            event.speaker_label.clone()
        }
        _ => None,
    }
}

fn matched_assignment() -> openasr_core::diarize::enrollment::SpeakerDisplayAssignment {
    openasr_core::diarize::enrollment::SpeakerDisplayAssignment {
        speaker_id: openasr_core::diarize::contract::SpeakerId(0),
        speaker: "Alice".to_string(),
        speaker_label: "SPEAKER_00".to_string(),
        speaker_person_id: None,
        speaker_snapshot_label: None,
    }
}

fn resolved_native_speaker_slot(
    assignment: Option<openasr_core::diarize::enrollment::SpeakerDisplayAssignment>,
) -> NativePendingSpeakerSlot {
    NativePendingSpeakerSlot::Resolved(assignment)
}

#[tokio::test]
async fn fallback_backend_result_omits_deprecated_profile_wire_field() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session.controller = Some(started_controller(
        "rt_fallback_identity",
        "whisper-large-v3-turbo",
    ));
    session.pending_utterance_speakers.insert(
        TranscriptUtteranceId("utt_match".to_string()),
        matched_assignment(),
    );

    session
        .apply_backend_result(BackendResult::Final(BackendSuccess {
            utterance_id: TranscriptUtteranceId("utt_match".to_string()),
            start_ms: 0,
            end_ms: 1_000,
            segment_id: TranscriptSegmentId("utt_match_seg_000001".to_string()),
            text: "hello".to_string(),
            language: None,
            words: Vec::new(),
        }))
        .await
        .unwrap();

    let event = event_receiver.try_recv().expect("transcript final");
    assert_eq!(event.event_type, "transcript.final");
    assert_eq!(envelope_speaker(&event), Some("Alice".to_string()));
    assert_eq!(
        envelope_speaker_label(&event),
        Some("SPEAKER_00".to_string())
    );
    assert!(
        serde_json::to_value(&event)
            .unwrap()
            .get("speaker_profile_id")
            .is_none()
    );
}

// Native true-streaming diarization labels bind to terminal transcripts in
// finalize order; a forced split's terminal segment (label not computed yet)
// stays unlabelled and must not consume another utterance's label.
#[tokio::test]
async fn native_speaker_labels_bind_in_finalize_order() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);

    // Split-terminal segment before utt_1's finalize: queue empty, no label.
    let mut early = native_transcript_final_envelope("utt_1", 1);
    session
        .stamp_native_transcript_speaker(NativeStreamingCommandKind::SplitUtterance, &mut early)
        .await;
    assert_eq!(envelope_speaker(&early), None);

    // Finalize queued utt_1's label; the next terminal transcript binds it.
    session
        .pending_native_speaker_labels
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(0),
            ),
        )));
    let mut terminal = native_transcript_final_envelope("utt_1", 2);
    session
        .stamp_native_transcript_speaker(NativeStreamingCommandKind::Finalize, &mut terminal)
        .await;
    assert_eq!(envelope_speaker(&terminal), Some("SPEAKER_00".to_string()));
    assert_eq!(envelope_speaker_label(&terminal), None);
    assert!(
        serde_json::to_value(&terminal)
            .unwrap()
            .get("speaker_profile_id")
            .is_none()
    );

    // Later events of the bound utterance (post-final revisions) reuse it.
    let mut replay = native_transcript_final_envelope("utt_1", 3);
    session
        .stamp_native_transcript_speaker(NativeStreamingCommandKind::Poll, &mut replay)
        .await;
    assert_eq!(envelope_speaker(&replay), Some("SPEAKER_00".to_string()));

    // The next utterance pops its own label, not a stale one.
    session
        .pending_native_speaker_labels
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(1),
            ),
        )));
    let mut second = native_transcript_final_envelope("utt_2", 4);
    session
        .stamp_native_transcript_speaker(NativeStreamingCommandKind::Finalize, &mut second)
        .await;
    assert_eq!(envelope_speaker(&second), Some("SPEAKER_01".to_string()));
}

#[tokio::test]
async fn native_split_terminal_does_not_steal_queued_finalize_label() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .pending_native_speaker_labels
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(0),
            ),
        )));

    let mut split_terminal = native_transcript_final_envelope("utt_split", 1);
    session
        .stamp_native_transcript_speaker(
            NativeStreamingCommandKind::SplitUtterance,
            &mut split_terminal,
        )
        .await;
    assert_eq!(envelope_speaker(&split_terminal), None);
    assert_eq!(session.pending_native_speaker_labels.len(), 1);
    assert!(
        !session
            .native_speaker_by_utterance
            .contains_key(&TranscriptUtteranceId("utt_split".to_string()))
    );

    let mut finalize_terminal = native_transcript_final_envelope("utt_final", 2);
    session
        .stamp_native_transcript_speaker(
            NativeStreamingCommandKind::Finalize,
            &mut finalize_terminal,
        )
        .await;
    assert_eq!(
        envelope_speaker(&finalize_terminal),
        Some("SPEAKER_00".to_string())
    );
    assert!(session.pending_native_speaker_labels.is_empty());
}

#[tokio::test]
async fn native_speaker_change_split_binds_split_label() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .pending_native_split_speaker_slots
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(1),
            ),
        )));

    let mut split_terminal = native_transcript_final_envelope("utt_split", 1);
    session
        .stamp_native_transcript_speaker(
            NativeStreamingCommandKind::SplitUtterance,
            &mut split_terminal,
        )
        .await;

    assert_eq!(
        envelope_speaker(&split_terminal),
        Some("SPEAKER_01".to_string())
    );
    assert!(session.pending_native_split_speaker_slots.is_empty());
    assert_eq!(
        session
            .native_speaker_by_utterance
            .get(&TranscriptUtteranceId("utt_split".to_string()))
            .and_then(|assignment| assignment.as_ref())
            .map(|assignment| assignment.speaker.as_str()),
        Some("SPEAKER_01")
    );
}

#[tokio::test]
async fn native_split_slots_bind_interleaved_max_and_speaker_change_outcomes() {
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .pending_native_split_speaker_slots
        .push_back(resolved_native_speaker_slot(None));
    session
        .pending_native_split_speaker_slots
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(1),
            ),
        )));

    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::SplitUtterance,
            vec![native_transcript_final_envelope("utt_max_split", 1)],
        )
        .await
        .unwrap();
    let max_split = event_receiver.try_recv().expect("max split terminal");
    assert_eq!(envelope_speaker(&max_split), None);
    assert_eq!(session.pending_native_split_speaker_slots.len(), 1);
    assert!(
        matches!(
            session
                .native_speaker_by_utterance
                .get(&TranscriptUtteranceId("utt_max_split".to_string())),
            Some(None)
        ),
        "the unlabelled max split must consume exactly its own slot"
    );

    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::SplitUtterance,
            vec![native_transcript_final_envelope("utt_speaker_change", 2)],
        )
        .await
        .unwrap();
    let speaker_change = event_receiver
        .try_recv()
        .expect("speaker-change split terminal");
    assert_eq!(
        envelope_speaker(&speaker_change),
        Some("SPEAKER_01".to_string())
    );
    assert!(session.pending_native_split_speaker_slots.is_empty());
}

#[tokio::test]
async fn native_speaker_label_stamping_omits_deprecated_profile_wire_field() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    session
        .pending_native_speaker_labels
        .push_back(resolved_native_speaker_slot(Some(matched_assignment())));

    let mut terminal = native_transcript_final_envelope("utt_match", 1);
    session
        .stamp_native_transcript_speaker(NativeStreamingCommandKind::Finalize, &mut terminal)
        .await;

    assert_eq!(envelope_speaker(&terminal), Some("Alice".to_string()));
    assert_eq!(
        envelope_speaker_label(&terminal),
        Some("SPEAKER_00".to_string())
    );
    assert!(
        serde_json::to_value(&terminal)
            .unwrap()
            .get("speaker_profile_id")
            .is_none()
    );
}

struct FixedSpeakerEmbedder;

impl openasr_core::diarize::embed::SpeakerEmbedder for FixedSpeakerEmbedder {
    fn embed(
        &self,
        _samples: &[f32],
        _sample_rate_hz: u32,
    ) -> Result<
        openasr_core::diarize::contract::SpeakerEmbedding,
        openasr_core::diarize::embed::EmbedError,
    > {
        Ok(openasr_core::diarize::contract::SpeakerEmbedding::l2_normalized(vec![1.0, 0.0]))
    }

    fn embedding_dim(&self) -> usize {
        2
    }
}

/// Cancels the owning realtime session from inside `embed`, then delegates to
/// a default `embed_batch` implementation. That default method observes only
/// the ggml per-job cancel publication, so it is a deterministic probe for the
/// `spawn_blocking` owner's `arm_for_native_decode` guard rather than merely a
/// second read of `TranscriptionControl::is_canceled`.
struct CancelInsideEmbedProbe {
    control: Arc<openasr_core::TranscriptionControl>,
    delegated_calls: Arc<AtomicUsize>,
}

struct CountingDelegatedEmbedder<'a> {
    calls: &'a AtomicUsize,
}

impl openasr_core::diarize::embed::SpeakerEmbedder for CountingDelegatedEmbedder<'_> {
    fn embed(
        &self,
        _samples: &[f32],
        _sample_rate_hz: u32,
    ) -> Result<
        openasr_core::diarize::contract::SpeakerEmbedding,
        openasr_core::diarize::embed::EmbedError,
    > {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(openasr_core::diarize::contract::SpeakerEmbedding::l2_normalized(vec![1.0, 0.0]))
    }

    fn embedding_dim(&self) -> usize {
        2
    }
}

impl openasr_core::diarize::embed::SpeakerEmbedder for CancelInsideEmbedProbe {
    fn embed(
        &self,
        samples: &[f32],
        sample_rate_hz: u32,
    ) -> Result<
        openasr_core::diarize::contract::SpeakerEmbedding,
        openasr_core::diarize::embed::EmbedError,
    > {
        self.control.request_cancel();
        let delegated = CountingDelegatedEmbedder {
            calls: self.delegated_calls.as_ref(),
        };
        let clips = [samples];
        openasr_core::diarize::embed::SpeakerEmbedder::embed_batch(
            &delegated,
            &clips,
            sample_rate_hz,
        )
        .into_iter()
        .next()
        .expect("one cancellation probe input produces one result")
    }

    fn embedding_dim(&self) -> usize {
        2
    }
}

struct PolaritySpeakerEmbedder;

impl openasr_core::diarize::embed::SpeakerEmbedder for PolaritySpeakerEmbedder {
    fn embed(
        &self,
        samples: &[f32],
        _sample_rate_hz: u32,
    ) -> Result<
        openasr_core::diarize::contract::SpeakerEmbedding,
        openasr_core::diarize::embed::EmbedError,
    > {
        let embedding = if samples.first().copied().unwrap_or_default() >= 0.0 {
            vec![1.0, 0.0]
        } else {
            vec![0.0, 1.0]
        };
        Ok(openasr_core::diarize::contract::SpeakerEmbedding::l2_normalized(embedding))
    }

    fn embedding_dim(&self) -> usize {
        2
    }
}

struct ThreeSpeakerEmbedder;

impl openasr_core::diarize::embed::SpeakerEmbedder for ThreeSpeakerEmbedder {
    fn embed(
        &self,
        samples: &[f32],
        _sample_rate_hz: u32,
    ) -> Result<
        openasr_core::diarize::contract::SpeakerEmbedding,
        openasr_core::diarize::embed::EmbedError,
    > {
        let first = samples.first().copied().unwrap_or_default();
        let embedding = if first > 0.5 {
            vec![0.0, 0.0, 1.0]
        } else if first < 0.0 {
            vec![0.0, 1.0, 0.0]
        } else {
            vec![1.0, 0.0, 0.0]
        };
        Ok(openasr_core::diarize::contract::SpeakerEmbedding::l2_normalized(embedding))
    }

    fn embedding_dim(&self) -> usize {
        3
    }
}

#[tokio::test]
async fn realtime_speaker_assignment_blocking_task_publishes_session_cancel() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let delegated_calls = Arc::new(AtomicUsize::new(0));
    let probe = Box::leak(Box::new(CancelInsideEmbedProbe {
        control: Arc::clone(&session.backend_control),
        delegated_calls: Arc::clone(&delegated_calls),
    }));
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(probe, 16_000));

    let assignment = session
        .assign_speaker_off_loop(
            vec![0.1; 16_000 * 3],
            openasr_core::diarize::streaming::StreamingDiarizePath::Native,
        )
        .await;

    assert!(session.backend_control.is_canceled());
    assert!(assignment.is_none());
    assert_eq!(
        delegated_calls.load(Ordering::SeqCst),
        0,
        "the nested embedder must observe the blocking owner's published cancel flag"
    );
}

#[tokio::test]
async fn realtime_speaker_change_blocking_task_publishes_session_cancel() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    let delegated_calls = Arc::new(AtomicUsize::new(0));
    let probe = Box::leak(Box::new(CancelInsideEmbedProbe {
        control: Arc::clone(&session.backend_control),
        delegated_calls: Arc::clone(&delegated_calls),
    }));
    session.native_speaker_change_detector = Some(
        openasr_core::diarize::streaming::StreamingSpeakerChangeDetector::with_embedder(
            probe, 16_000,
        ),
    );
    session.native_diarize_samples = vec![0.1; 16_000 * 5];

    let change = session.detect_native_speaker_change_off_loop().await;

    assert!(session.backend_control.is_canceled());
    assert!(change.is_none());
    assert_eq!(
        delegated_calls.load(Ordering::SeqCst),
        0,
        "speaker-change embedding must inherit the same published cancel flag"
    );
}

// A stop mid-speech never reaches the VAD SpeechStopped path, so the session
// finish must diarize the retained in-flight audio itself: queueing from the
// retained samples labels the Finish-induced terminal transcript.
#[tokio::test]
async fn finish_mid_speech_labels_inflight_utterance_from_retained_samples() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    static EMBEDDER: FixedSpeakerEmbedder = FixedSpeakerEmbedder;
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));
    session.native_diarize_samples = vec![0.1; 16_000 * 3];

    session.queue_native_speaker_label().await;

    assert!(session.native_diarize_samples.is_empty());
    let mut terminal = native_transcript_final_envelope("utt_1", 1);
    session
        .stamp_native_transcript_speaker(NativeStreamingCommandKind::Finish, &mut terminal)
        .await;
    assert_eq!(envelope_speaker(&terminal), Some("SPEAKER_00".to_string()));
}

#[tokio::test]
async fn finish_empty_terminal_transcript_does_not_learn_or_stamp_speaker() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    static EMBEDDER: ThreeSpeakerEmbedder = ThreeSpeakerEmbedder;
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));

    let diarizer = session.streaming_diarizer.as_mut().expect("diarizer");
    let first = diarizer
        .assign_with_path(
            &vec![0.1; 16_000 * 3],
            16_000,
            openasr_core::diarize::streaming::StreamingDiarizePath::Native,
        )
        .expect("first speaker");
    let second = diarizer
        .assign_with_path(
            &vec![-0.1; 16_000 * 3],
            16_000,
            openasr_core::diarize::streaming::StreamingDiarizePath::Native,
        )
        .expect("second speaker");
    assert_eq!(first.speaker, "SPEAKER_00");
    assert_eq!(second.speaker, "SPEAKER_01");
    assert_eq!(diarizer.registry().speaker_count(), 2);

    session.native_diarize_samples = vec![0.7; 16_000 * 3];

    session.queue_native_speaker_label().await;
    assert!(session.native_diarize_samples.is_empty());
    assert_eq!(session.pending_native_speaker_labels.len(), 1);
    assert_eq!(
        session
            .streaming_diarizer
            .as_ref()
            .expect("diarizer kept")
            .registry()
            .speaker_count(),
        2,
        "queueing close-time samples must not learn SPEAKER_02 before transcript text is known"
    );

    let mut terminal = native_transcript_final_envelope_with_text("utt_empty", 1, "");
    session
        .stamp_native_transcript_speaker(NativeStreamingCommandKind::Finish, &mut terminal)
        .await;

    assert_eq!(envelope_speaker(&terminal), None);
    assert!(session.pending_native_speaker_labels.is_empty());
    assert!(
        !session
            .native_speaker_by_utterance
            .contains_key(&TranscriptUtteranceId("utt_empty".to_string()))
    );
    assert_eq!(
        session
            .streaming_diarizer
            .as_ref()
            .expect("diarizer kept")
            .registry()
            .speaker_count(),
        2
    );
}

#[tokio::test]
async fn native_max_utterance_boundary_resets_diarization_for_later_speaker_change() {
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    static EMBEDDER: PolaritySpeakerEmbedder = PolaritySpeakerEmbedder;
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));
    session.native_speaker_change_detector = Some(
        openasr_core::diarize::streaming::StreamingSpeakerChangeDetector::with_embedder(
            &EMBEDDER, 16_000,
        ),
    );

    session.native_diarize_samples = vec![0.1; 16_000 * 30];
    assert!(
        !session
            .maybe_split_native_on_speaker_change()
            .await
            .unwrap(),
        "same-speaker speech at the retention cap should only advance the detector"
    );

    session
        .queue_native_max_utterance_split_speaker_slot()
        .await;

    assert!(session.native_diarize_samples.is_empty());
    assert_eq!(session.pending_native_split_speaker_slots.len(), 1);
    assert!(matches!(
        session.pending_native_split_speaker_slots.front(),
        Some(NativePendingSpeakerSlot::DeferredSamples(_))
    ));

    let mut post_boundary = vec![0.1; 16_000 * 5 / 2];
    post_boundary.extend(vec![-0.1; 16_000 * 5 / 2]);
    session.native_diarize_samples = post_boundary;

    assert!(
        session
            .maybe_split_native_on_speaker_change()
            .await
            .unwrap(),
        "detector must continue analyzing after the max-duration boundary"
    );
    assert_eq!(
        session.pending_native_split_speaker_slots.len(),
        2,
        "speaker-change split queues behind the prior max-duration split"
    );
    assert_eq!(session.native_diarize_samples.len(), 16_000 * 5 / 2);
}

// ---------------------------------------------------------------------------
// Retroactive speaker attribution (speakerless sentence finals + change-split
// word reattribution).
// ---------------------------------------------------------------------------

fn native_final_envelope_with(
    utterance: &str,
    segment: &str,
    seq: u64,
    revision: u64,
    text: &str,
    start_ms: u64,
    end_ms: u64,
    words: Vec<RealtimeTranscriptWord>,
) -> RealtimeEventEnvelope {
    let event = RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(
        openasr_core::RealtimeTranscriptFinal {
            utterance_id: TranscriptUtteranceId(utterance.to_string()),
            segment_id: TranscriptSegmentId(segment.to_string()),
            revision,
            text: text.to_string(),
            start_ms,
            end_ms,
            is_final: true,
            words,
            language: None,
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
        },
    ));
    RealtimeEventEnvelope {
        event_type: event.event_type(),
        session_id: RealtimeSessionId("rt_test".to_string()),
        event_id: openasr_core::RealtimeEventId(format!("evt_{seq:06}")),
        seq,
        created_at: timestamp_now(),
        trace_id: None,
        request_id: None,
        event,
    }
}

fn rt_word(word: &str, start_ms: u64, end_ms: u64) -> RealtimeTranscriptWord {
    RealtimeTranscriptWord {
        word: word.to_string(),
        start_ms,
        end_ms,
        confidence: None,
    }
}

fn revision_event(envelope: &RealtimeEventEnvelope) -> &openasr_core::RealtimeTranscriptRevision {
    match &envelope.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Revision(event)) => event,
        other => panic!("expected transcript.revision, got {other:?}"),
    }
}

fn final_event(envelope: &RealtimeEventEnvelope) -> &openasr_core::RealtimeTranscriptFinal {
    match &envelope.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(event)) => event,
        other => panic!("expected transcript.final, got {other:?}"),
    }
}

// A mid-utterance sentence-cut final goes to the client before the
// utterance's label binds (labels bind on the terminal transcript). Once the
// label binds, the speakerless line must be revised retroactively with the
// speaker attached, referencing the client-visible event id it revises.
#[tokio::test]
async fn speakerless_sentence_final_is_revised_when_the_label_binds() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    static EMBEDDER: FixedSpeakerEmbedder = FixedSpeakerEmbedder;
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));

    // Sentence cut emitted from a partial Poll: no label exists yet.
    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::Poll,
            vec![native_final_envelope_with(
                "utt_1",
                "seg_a",
                1,
                5,
                "第一句。",
                0,
                2_000,
                Vec::new(),
            )],
        )
        .await
        .unwrap();
    let sentence = event_receiver.try_recv().expect("sentence final");
    assert_eq!(sentence.event_type, "transcript.final");
    assert_eq!(envelope_speaker(&sentence), None);
    assert_eq!(session.native_speakerless_finals.len(), 1);

    // Terminal final binds the utterance label.
    session
        .pending_native_speaker_labels
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(0),
            ),
        )));
    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::Finalize,
            vec![native_final_envelope_with(
                "utt_1",
                "seg_b",
                2,
                7,
                "第二句。",
                2_000,
                4_000,
                Vec::new(),
            )],
        )
        .await
        .unwrap();

    let terminal = event_receiver.try_recv().expect("terminal final");
    assert_eq!(terminal.event_type, "transcript.final");
    assert_eq!(envelope_speaker(&terminal), Some("SPEAKER_00".to_string()));

    let revision = event_receiver.try_recv().expect("retroactive revision");
    assert_eq!(revision.event_type, "transcript.revision");
    let revision = revision_event(&revision);
    assert_eq!(revision.segment_id.0, "seg_a");
    assert_eq!(revision.text, "第一句。");
    assert_eq!(revision.revision, 6, "one past the original final");
    assert!(revision.is_final);
    assert_eq!(revision.speaker.as_deref(), Some("SPEAKER_00"));
    assert_eq!(
        revision.revises_event_id.as_ref().map(|id| id.0.as_str()),
        Some(sentence.event_id.0.as_str()),
        "must reference the client-visible id of the original final"
    );
    assert!(session.native_speakerless_finals.is_empty());
}

// A speakerless final whose utterance resolves UNLABELLED must be dropped
// without a revision; records of finished utterances must not leak across
// utterances.
#[tokio::test]
async fn speakerless_final_of_unlabelled_utterance_is_dropped() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    static EMBEDDER: FixedSpeakerEmbedder = FixedSpeakerEmbedder;
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));

    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::Poll,
            vec![native_final_envelope_with(
                "utt_1",
                "seg_a",
                1,
                5,
                "第一句。",
                0,
                2_000,
                Vec::new(),
            )],
        )
        .await
        .unwrap();
    let _ = event_receiver.try_recv().expect("sentence final");

    // Terminal binds an explicit None (unlabelled short/low-confidence).
    session
        .pending_native_speaker_labels
        .push_back(resolved_native_speaker_slot(None));
    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::Finalize,
            vec![native_final_envelope_with(
                "utt_1",
                "seg_b",
                2,
                7,
                "第二句。",
                2_000,
                4_000,
                Vec::new(),
            )],
        )
        .await
        .unwrap();
    let terminal = event_receiver.try_recv().expect("terminal final");
    assert_eq!(envelope_speaker(&terminal), None);
    assert!(
        event_receiver.try_recv().is_err(),
        "no retroactive revision for an unlabelled utterance"
    );
    assert!(session.native_speakerless_finals.is_empty());
}

// Speaker-change split with word timestamps: the trailing words after the
// estimated change point are carved off the OLD speaker's terminal final
// (trim revision) and re-emitted as their own segment, which is relabelled
// once the NEXT utterance's speaker binds.
#[tokio::test]
async fn speaker_change_split_reattributes_trailing_words_to_the_new_speaker() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    static EMBEDDER: FixedSpeakerEmbedder = FixedSpeakerEmbedder;
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));

    // OLD speaker's label for the split's "before" audio, and the change
    // point estimate queued by the speaker-change split.
    session
        .pending_native_split_speaker_slots
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(0),
            ),
        )));
    session
        .pending_native_split_change_points
        .push_back(Some(25_500));

    let words = vec![
        rt_word("还特意给出了具体的过程", 22_000, 25_400),
        rt_word("那现在", 25_700, 26_500),
        rt_word("又回到了我", 26_500, 27_600),
    ];
    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::SplitUtterance,
            vec![native_final_envelope_with(
                "utt_old",
                "seg_x",
                1,
                9,
                "还特意给出了具体的过程。那现在又回到了我。",
                22_000,
                27_600,
                words,
            )],
        )
        .await
        .unwrap();

    let original = event_receiver.try_recv().expect("split terminal final");
    assert_eq!(original.event_type, "transcript.final");
    assert_eq!(envelope_speaker(&original), Some("SPEAKER_00".to_string()));

    let trimmed = event_receiver.try_recv().expect("trim revision");
    assert_eq!(trimmed.event_type, "transcript.revision");
    let trimmed = revision_event(&trimmed);
    assert_eq!(trimmed.segment_id.0, "seg_x");
    assert_eq!(trimmed.text, "还特意给出了具体的过程。");
    assert_eq!(trimmed.end_ms, 25_400);
    assert_eq!(trimmed.revision, 10);
    assert_eq!(trimmed.speaker.as_deref(), Some("SPEAKER_00"));
    assert_eq!(
        trimmed.revises_event_id.as_ref().map(|id| id.0.as_str()),
        Some(original.event_id.0.as_str())
    );

    let moved = event_receiver.try_recv().expect("moved tail final");
    assert_eq!(moved.event_type, "transcript.final");
    let moved_final = final_event(&moved);
    assert_eq!(moved_final.segment_id.0, "seg_x_sw");
    assert_eq!(moved_final.text, "那现在又回到了我。");
    assert_eq!(moved_final.start_ms, 25_700);
    assert_eq!(moved_final.speaker, None, "new speaker not known yet");
    assert_eq!(session.pending_split_tail_relabels.len(), 1);

    // The NEXT utterance's terminal binds the NEW speaker; the moved tail is
    // relabelled with it.
    session
        .pending_native_speaker_labels
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(1),
            ),
        )));
    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::Finalize,
            vec![native_final_envelope_with(
                "utt_new",
                "seg_y",
                2,
                3,
                "你能听出来这个声音是我吗？",
                27_600,
                31_000,
                Vec::new(),
            )],
        )
        .await
        .unwrap();
    let new_terminal = event_receiver.try_recv().expect("new utterance terminal");
    assert_eq!(
        envelope_speaker(&new_terminal),
        Some("SPEAKER_01".to_string())
    );
    let relabel = event_receiver.try_recv().expect("tail relabel revision");
    assert_eq!(relabel.event_type, "transcript.revision");
    let relabel = revision_event(&relabel);
    assert_eq!(relabel.segment_id.0, "seg_x_sw");
    assert_eq!(relabel.text, "那现在又回到了我。");
    assert_eq!(relabel.speaker.as_deref(), Some("SPEAKER_01"));
    assert_eq!(
        relabel.revises_event_id.as_ref().map(|id| id.0.as_str()),
        Some(moved.event_id.0.as_str())
    );
    assert!(session.pending_split_tail_relabels.is_empty());
}

// Families without realtime word timestamps cannot carve the text faithfully:
// the change point must be consumed without any reattribution (current
// behavior preserved).
#[tokio::test]
async fn speaker_change_split_without_words_falls_back_to_no_reattribution() {
    let (event_sender, mut event_receiver) = mpsc::channel(16);
    let mut session = WsSession::new(ServerRuntime::default(), test_distribution(), event_sender);
    static EMBEDDER: FixedSpeakerEmbedder = FixedSpeakerEmbedder;
    session.streaming_diarizer =
        Some(openasr_core::diarize::streaming::StreamingDiarizer::with_embedder(&EMBEDDER, 16_000));
    session
        .pending_native_split_speaker_slots
        .push_back(resolved_native_speaker_slot(Some(
            openasr_core::diarize::enrollment::SpeakerDisplayAssignment::anonymous(
                openasr_core::diarize::contract::SpeakerId(0),
            ),
        )));
    session
        .pending_native_split_change_points
        .push_back(Some(25_500));

    session
        .forward_native_streaming_events(
            NativeStreamingCommandKind::SplitUtterance,
            vec![native_final_envelope_with(
                "utt_old",
                "seg_x",
                1,
                9,
                "还特意给出了具体的过程。那现在又回到了我。",
                22_000,
                27_600,
                Vec::new(),
            )],
        )
        .await
        .unwrap();

    let original = event_receiver.try_recv().expect("split terminal final");
    assert_eq!(original.event_type, "transcript.final");
    assert!(
        event_receiver.try_recv().is_err(),
        "no synthetic events without word anchors"
    );
    assert!(session.pending_native_split_change_points.is_empty());
    assert!(session.pending_split_tail_relabels.is_empty());
}

#[test]
fn diarize_sample_spans_map_split_samples_to_stream_time() {
    // Three 320-sample frames retained at 1 000/1 020/1 040 ms.
    let spans = vec![(0usize, 1_000u64), (320, 1_020), (640, 1_040)];
    assert_eq!(diarize_sample_abs_ms(&spans, 0), Some(1_000));
    assert_eq!(diarize_sample_abs_ms(&spans, 160), Some(1_010));
    assert_eq!(diarize_sample_abs_ms(&spans, 320), Some(1_020));
    assert_eq!(diarize_sample_abs_ms(&spans, 800), Some(1_050));
    assert_eq!(diarize_sample_abs_ms(&[], 100), None);

    // Rebase after carving 480 samples off the front: the straddled anchor
    // becomes the new head at its mid-frame time.
    let rebased = rebase_diarize_sample_spans(spans, 480);
    assert_eq!(rebased, vec![(0, 1_030), (160, 1_040)]);
    assert_eq!(diarize_sample_abs_ms(&rebased, 0), Some(1_030));
}

#[derive(Debug, serde::Serialize)]
struct HostOwnerAttributionReport {
    schema: &'static str,
    /// The input path is intentionally redacted. The report is a durable
    /// diagnostic artifact and must not turn a private home path into evidence.
    pack_path: &'static str,
    pack_sha256: String,
    model_id: String,
    requested_backend: String,
    requested_target: String,
    observed_providers: Vec<String>,
    attribution: HostOwnerAttribution,
    warmup_to_offline_delta: RuntimeReceiptIdentityDelta,
    baseline: openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
    after_startup_warmup: openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
    after_offline_transcribe: openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
}

#[derive(Debug, serde::Serialize, PartialEq, Eq)]
enum HostOwnerAttribution {
    SupportedEquivalentDuplicatedWeights,
    RejectedSingleOrNonEquivalentOwners,
    AttributionIncomplete,
}

#[derive(Debug, Clone, serde::Serialize, PartialEq, Eq)]
struct RuntimeReceiptIdentityDelta {
    owner_ids_added: Vec<openasr_core::runtime_receipts::RuntimeOwnerId>,
    owner_ids_removed: Vec<openasr_core::runtime_receipts::RuntimeOwnerId>,
    resource_ids_added: Vec<openasr_core::runtime_receipts::RuntimeResourceId>,
    resource_ids_removed: Vec<openasr_core::runtime_receipts::RuntimeResourceId>,
    /// Final live resources whose retained-byte evidence was newly observed or changed
    /// after warm-up. This is stronger than an event-count delta because it names
    /// the retained evidence that belongs to an active offline owner.
    offline_owned_retained_resource_ids: Vec<openasr_core::runtime_receipts::RuntimeResourceId>,
    event_count_before: usize,
    event_count_after: usize,
}

impl RuntimeReceiptIdentityDelta {
    fn has_observable_change(&self) -> bool {
        !self.owner_ids_added.is_empty()
            || !self.resource_ids_added.is_empty()
            || !self.offline_owned_retained_resource_ids.is_empty()
    }
}

fn hash_file_sha256(path: &std::path::Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(hex::encode(digest.finalize()))
}

fn receipt_provider_names(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
) -> Vec<String> {
    let mut providers = snapshot
        .events
        .iter()
        .filter_map(|event| match event {
            openasr_core::runtime_receipts::RuntimeReceiptEvent::OwnerCreated {
                descriptor,
                ..
            } => receipt_descriptor_lane(descriptor).map(|lane| lane.provider.as_str().to_string()),
            _ => None,
        })
        .collect::<Vec<_>>();
    providers.sort();
    providers.dedup();
    providers
}

fn receipt_lanes(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
) -> Vec<openasr_core::runtime_receipts::SafeExecutionLaneProjection> {
    let mut lanes = snapshot
        .events
        .iter()
        .filter_map(|event| match event {
            openasr_core::runtime_receipts::RuntimeReceiptEvent::OwnerCreated {
                descriptor,
                ..
            } => receipt_descriptor_lane(descriptor),
            _ => None,
        })
        .collect::<Vec<_>>();
    lanes.sort_by_key(|lane| format!("{lane:?}"));
    lanes.dedup();
    lanes
}

fn receipt_descriptor_lane(
    descriptor: &openasr_core::runtime_receipts::RuntimeOwnerDescriptor,
) -> Option<openasr_core::runtime_receipts::SafeExecutionLaneProjection> {
    match descriptor.placement {
        openasr_core::runtime_receipts::RuntimeOwnerPlacement::LaneBound(lane) => Some(lane),
        openasr_core::runtime_receipts::RuntimeOwnerPlacement::HostNeutral
        | openasr_core::runtime_receipts::RuntimeOwnerPlacement::Unknown => None,
    }
}

fn is_active_resource_state(state: openasr_core::runtime_receipts::RuntimeResourceState) -> bool {
    matches!(
        state,
        openasr_core::runtime_receipts::RuntimeResourceState::Reserved
            | openasr_core::runtime_receipts::RuntimeResourceState::Reconciled
            | openasr_core::runtime_receipts::RuntimeResourceState::Committed
            | openasr_core::runtime_receipts::RuntimeResourceState::Quarantined
    )
}

fn validate_resource_identity_projection(
    scope_id: openasr_core::NativeExecutionScopeId,
    owner_ids: impl IntoIterator<Item = openasr_core::runtime_receipts::RuntimeOwnerId>,
    resources: impl IntoIterator<
        Item = (
            openasr_core::runtime_receipts::RuntimeOwnerId,
            openasr_core::runtime_receipts::RuntimeResourceId,
            openasr_core::runtime_receipts::RuntimeResourceId,
        ),
    >,
) -> Result<(), ()> {
    let mut seen_owners = BTreeSet::new();
    for owner_id in owner_ids {
        if owner_id.scope_id != scope_id || !seen_owners.insert(owner_id) {
            return Err(());
        }
    }

    let mut seen_resources = BTreeSet::new();
    for (owner_id, map_key, resource_id) in resources {
        if owner_id.scope_id != scope_id
            || map_key.scope_id != scope_id
            || resource_id.scope_id != scope_id
            || map_key != resource_id
            || !seen_resources.insert(resource_id)
        {
            return Err(());
        }
    }
    Ok(())
}

fn validate_snapshot_identity_invariants(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
) -> Result<(), ()> {
    use openasr_core::runtime_receipts::RuntimeReceiptEvent;

    let owner_ids = snapshot.live_owners.iter().map(|owner| owner.id);
    let resources = snapshot.live_owners.iter().flat_map(|owner| {
        owner
            .resources
            .iter()
            .map(move |(map_key, resource)| (owner.id, *map_key, resource.id))
    });
    validate_resource_identity_projection(snapshot.scope_id, owner_ids, resources)?;

    for event in &snapshot.events {
        let (owner_id, resource_id) = match event {
            RuntimeReceiptEvent::OwnerCreated { owner_id, .. }
            | RuntimeReceiptEvent::OwnerReused { owner_id, .. }
            | RuntimeReceiptEvent::OwnerReleased { owner_id, .. } => (*owner_id, None),
            RuntimeReceiptEvent::ResourceAcquired {
                owner_id,
                resource_id,
                ..
            }
            | RuntimeReceiptEvent::ResourceStateChanged {
                owner_id,
                resource_id,
                ..
            }
            | RuntimeReceiptEvent::ResourceReleased {
                owner_id,
                resource_id,
                ..
            } => (*owner_id, Some(*resource_id)),
        };
        if owner_id.scope_id != snapshot.scope_id
            || resource_id.is_some_and(|id| id.scope_id != snapshot.scope_id)
        {
            return Err(());
        }
    }
    Ok(())
}

fn is_valid_resource_state_transition(
    current: openasr_core::runtime_receipts::RuntimeResourceState,
    next: openasr_core::runtime_receipts::RuntimeResourceState,
) -> bool {
    use openasr_core::runtime_receipts::RuntimeResourceState;

    matches!(
        (current, next),
        (
            RuntimeResourceState::Reserved,
            RuntimeResourceState::Reconciled
        ) | (
            RuntimeResourceState::Reserved,
            RuntimeResourceState::Committed
        ) | (
            RuntimeResourceState::Reserved,
            RuntimeResourceState::Quarantined
        ) | (
            RuntimeResourceState::Reserved,
            RuntimeResourceState::Released
        ) | (
            RuntimeResourceState::Reconciled,
            RuntimeResourceState::Committed
        ) | (
            RuntimeResourceState::Committed,
            RuntimeResourceState::Quarantined
        ) | (
            RuntimeResourceState::Committed,
            RuntimeResourceState::Released
        )
    )
}

fn receipt_identity_sets(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
) -> Result<
    (
        BTreeSet<openasr_core::runtime_receipts::RuntimeOwnerId>,
        BTreeSet<openasr_core::runtime_receipts::RuntimeResourceId>,
    ),
    (),
> {
    validate_snapshot_identity_invariants(snapshot)?;
    let owner_ids = snapshot
        .live_owners
        .iter()
        .map(|owner| owner.id)
        .collect::<BTreeSet<_>>();
    let resource_ids = snapshot
        .live_owners
        .iter()
        .flat_map(|owner| {
            owner.resources.values().filter_map(|resource| {
                is_active_resource_state(resource.state).then_some(resource.id)
            })
        })
        .collect::<BTreeSet<_>>();
    Ok((owner_ids, resource_ids))
}

fn live_retained_resource_metrics(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
) -> Result<BTreeMap<openasr_core::runtime_receipts::RuntimeResourceId, Option<u64>>, ()> {
    use openasr_core::runtime_receipts::RuntimeReceiptMetric;

    validate_snapshot_identity_invariants(snapshot)?;
    let mut retained_by_resource = BTreeMap::new();
    for owner in &snapshot.live_owners {
        for resource in owner.resources.values() {
            if !is_active_resource_state(resource.state) {
                continue;
            }
            let retained = match resource.descriptor.retained {
                RuntimeReceiptMetric::Known(bytes) => Some(bytes),
                RuntimeReceiptMetric::Unavailable | RuntimeReceiptMetric::Unknown => None,
            };
            if retained_by_resource.insert(resource.id, retained).is_some() {
                return Err(());
            }
        }
    }
    Ok(retained_by_resource)
}

fn receipt_identity_delta(
    before: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
    after: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
) -> Result<RuntimeReceiptIdentityDelta, ()> {
    if before.scope_id != after.scope_id {
        return Err(());
    }
    let (before_owners, before_resources) = receipt_identity_sets(before)?;
    let (after_owners, after_resources) = receipt_identity_sets(after)?;
    let before_retained = live_retained_resource_metrics(before)?;
    let after_retained = live_retained_resource_metrics(after)?;
    let offline_owned_retained_resource_ids = after_retained
        .into_iter()
        .filter_map(|(resource_id, retained)| {
            retained
                .is_some()
                .then(|| before_retained.get(&resource_id) != Some(&retained))
                .and_then(|changed| changed.then_some(resource_id))
        })
        .collect();
    Ok(RuntimeReceiptIdentityDelta {
        owner_ids_added: after_owners.difference(&before_owners).copied().collect(),
        owner_ids_removed: before_owners.difference(&after_owners).copied().collect(),
        resource_ids_added: after_resources
            .difference(&before_resources)
            .copied()
            .collect(),
        resource_ids_removed: before_resources
            .difference(&after_resources)
            .copied()
            .collect(),
        offline_owned_retained_resource_ids,
        event_count_before: before.events.len(),
        event_count_after: after.events.len(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WeightObservation<Owner, Key> {
    owner_id: Owner,
    key: Key,
    retained_bytes: u64,
}

/// A duplicate is supported only across owner boundaries. Keeping this as a
/// small generic function makes the owner-id rule independently testable and
/// prevents a future snapshot projection from accidentally dropping owner.id.
fn classify_equivalent_weight_resources<Owner, Key>(
    resources: &[WeightObservation<Owner, Key>],
    expected_retained: u64,
    retained_tolerance: u64,
) -> HostOwnerAttribution
where
    Owner: PartialEq,
    Key: PartialEq,
{
    if resources.is_empty() {
        return HostOwnerAttribution::AttributionIncomplete;
    }
    let mut distinct_owner_equivalent = false;
    for (index, left) in resources.iter().enumerate() {
        for right in resources.iter().skip(index + 1) {
            if left.key == right.key
                && left.retained_bytes.abs_diff(expected_retained) <= retained_tolerance
                && right.retained_bytes.abs_diff(expected_retained) <= retained_tolerance
                && left.owner_id != right.owner_id
            {
                distinct_owner_equivalent = true;
            }
        }
    }
    if distinct_owner_equivalent {
        HostOwnerAttribution::SupportedEquivalentDuplicatedWeights
    } else {
        HostOwnerAttribution::RejectedSingleOrNonEquivalentOwners
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HistoricalWeight {
    owner_id: openasr_core::runtime_receipts::RuntimeOwnerId,
    resource_id: openasr_core::runtime_receipts::RuntimeResourceId,
    key: (
        openasr_core::runtime_receipts::RedactedIdentity,
        openasr_core::runtime_receipts::RedactedIdentity,
        openasr_core::runtime_receipts::SafeExecutionLaneProjection,
        openasr_core::runtime_receipts::RedactedIdentity,
        openasr_core::runtime_receipts::SafeMemoryDomainProjection,
    ),
    retained_bytes: u64,
}

#[derive(Debug, Clone)]
struct ReplayedOwner {
    descriptor: Option<openasr_core::runtime_receipts::RuntimeOwnerDescriptor>,
    released: bool,
}

#[derive(Debug, Clone)]
struct ReplayedResource {
    descriptor: Option<openasr_core::runtime_receipts::RuntimeResourceDescriptor>,
    state: openasr_core::runtime_receipts::RuntimeResourceState,
    released: bool,
    release_event_seen: bool,
}

#[derive(Debug, Clone)]
enum ReceiptLifecycleEvent {
    OwnerCreated {
        owner_id: openasr_core::runtime_receipts::RuntimeOwnerId,
        descriptor: Option<openasr_core::runtime_receipts::RuntimeOwnerDescriptor>,
    },
    OwnerReused {
        owner_id: openasr_core::runtime_receipts::RuntimeOwnerId,
    },
    OwnerReleased {
        owner_id: openasr_core::runtime_receipts::RuntimeOwnerId,
    },
    ResourceAcquired {
        owner_id: openasr_core::runtime_receipts::RuntimeOwnerId,
        resource_id: openasr_core::runtime_receipts::RuntimeResourceId,
        descriptor: Option<openasr_core::runtime_receipts::RuntimeResourceDescriptor>,
    },
    ResourceStateChanged {
        owner_id: openasr_core::runtime_receipts::RuntimeOwnerId,
        resource_id: openasr_core::runtime_receipts::RuntimeResourceId,
        state: openasr_core::runtime_receipts::RuntimeResourceState,
        descriptor: Option<openasr_core::runtime_receipts::RuntimeResourceDescriptor>,
    },
    ResourceReleased {
        owner_id: openasr_core::runtime_receipts::RuntimeOwnerId,
        resource_id: openasr_core::runtime_receipts::RuntimeResourceId,
    },
}

#[derive(Debug, Default)]
struct ReplayedReceiptLifecycle {
    owners: BTreeMap<openasr_core::runtime_receipts::RuntimeOwnerId, ReplayedOwner>,
    resources: BTreeMap<
        (
            openasr_core::runtime_receipts::RuntimeOwnerId,
            openasr_core::runtime_receipts::RuntimeResourceId,
        ),
        ReplayedResource,
    >,
    saw_release: bool,
}

fn replay_receipt_lifecycle(
    events: impl IntoIterator<Item = ReceiptLifecycleEvent>,
) -> Result<ReplayedReceiptLifecycle, ()> {
    use openasr_core::runtime_receipts::RuntimeResourceState;

    let mut replay = ReplayedReceiptLifecycle::default();
    for event in events {
        match event {
            ReceiptLifecycleEvent::OwnerCreated {
                owner_id,
                descriptor,
            } => {
                if replay
                    .owners
                    .insert(
                        owner_id,
                        ReplayedOwner {
                            descriptor,
                            released: false,
                        },
                    )
                    .is_some()
                {
                    return Err(());
                }
            }
            ReceiptLifecycleEvent::OwnerReused { owner_id } => {
                let Some(owner) = replay.owners.get(&owner_id) else {
                    return Err(());
                };
                if owner.released {
                    return Err(());
                }
            }
            ReceiptLifecycleEvent::OwnerReleased { owner_id } => {
                let Some(owner) = replay.owners.get(&owner_id) else {
                    return Err(());
                };
                if owner.released {
                    return Err(());
                }
                if replay
                    .resources
                    .iter()
                    .any(|((resource_owner, _), resource)| {
                        *resource_owner == owner_id && !resource.released
                    })
                {
                    return Err(());
                }
                replay
                    .owners
                    .get_mut(&owner_id)
                    .expect("owner was checked above")
                    .released = true;
                replay.saw_release = true;
            }
            ReceiptLifecycleEvent::ResourceAcquired {
                owner_id,
                resource_id,
                descriptor,
            } => {
                let Some(owner) = replay.owners.get(&owner_id) else {
                    return Err(());
                };
                if owner.released
                    || replay
                        .resources
                        .insert(
                            (owner_id, resource_id),
                            ReplayedResource {
                                descriptor,
                                state: RuntimeResourceState::Reserved,
                                released: false,
                                release_event_seen: false,
                            },
                        )
                        .is_some()
                {
                    return Err(());
                }
            }
            ReceiptLifecycleEvent::ResourceStateChanged {
                owner_id,
                resource_id,
                state,
                descriptor,
            } => {
                let Some(owner) = replay.owners.get(&owner_id) else {
                    return Err(());
                };
                if owner.released {
                    return Err(());
                }
                let Some(resource) = replay.resources.get_mut(&(owner_id, resource_id)) else {
                    return Err(());
                };
                if resource.released || !is_valid_resource_state_transition(resource.state, state) {
                    return Err(());
                }
                resource.descriptor = descriptor;
                resource.state = state;
                if state == RuntimeResourceState::Released {
                    resource.released = true;
                    replay.saw_release = true;
                }
            }
            ReceiptLifecycleEvent::ResourceReleased {
                owner_id,
                resource_id,
            } => {
                let Some(owner) = replay.owners.get(&owner_id) else {
                    return Err(());
                };
                if owner.released {
                    return Err(());
                }
                let Some(resource) = replay.resources.get_mut(&(owner_id, resource_id)) else {
                    return Err(());
                };
                if resource.release_event_seen {
                    return Err(());
                }
                resource.released = true;
                resource.release_event_seen = true;
                resource.state = RuntimeResourceState::Released;
                replay.saw_release = true;
            }
        }
    }
    Ok(replay)
}

fn historical_weights(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
) -> Result<Vec<HistoricalWeight>, ()> {
    use openasr_core::runtime_receipts::{RuntimeReceiptEvent, RuntimeReceiptMetric};

    validate_snapshot_identity_invariants(snapshot)?;
    let lifecycle_events = snapshot.events.iter().map(|event| match event {
        RuntimeReceiptEvent::OwnerCreated {
            owner_id,
            descriptor,
            ..
        } => ReceiptLifecycleEvent::OwnerCreated {
            owner_id: *owner_id,
            descriptor: Some(*descriptor),
        },
        RuntimeReceiptEvent::OwnerReused { owner_id, .. } => ReceiptLifecycleEvent::OwnerReused {
            owner_id: *owner_id,
        },
        RuntimeReceiptEvent::OwnerReleased { owner_id, .. } => {
            ReceiptLifecycleEvent::OwnerReleased {
                owner_id: *owner_id,
            }
        }
        RuntimeReceiptEvent::ResourceAcquired {
            owner_id,
            resource_id,
            descriptor,
            ..
        } => ReceiptLifecycleEvent::ResourceAcquired {
            owner_id: *owner_id,
            resource_id: *resource_id,
            descriptor: Some(descriptor.clone()),
        },
        RuntimeReceiptEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state,
            descriptor,
            ..
        } => ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id: *owner_id,
            resource_id: *resource_id,
            state: *state,
            descriptor: Some(descriptor.clone()),
        },
        RuntimeReceiptEvent::ResourceReleased {
            owner_id,
            resource_id,
            ..
        } => ReceiptLifecycleEvent::ResourceReleased {
            owner_id: *owner_id,
            resource_id: *resource_id,
        },
    });
    let replay = replay_receipt_lifecycle(lifecycle_events)?;

    // A release proves that the corresponding historical evidence is no longer
    // live at snapshot time. Never turn it into a duplicate-weight claim.
    if replay.saw_release {
        return Err(());
    }
    let mut replay_active_resource_ids = BTreeSet::new();
    for ((_, resource_id), resource) in &replay.resources {
        if !resource.released
            && is_active_resource_state(resource.state)
            && !replay_active_resource_ids.insert(*resource_id)
        {
            return Err(());
        }
    }
    if replay.owners.is_empty() || replay.resources.is_empty() {
        return Err(());
    }

    let mut snapshot_owners = BTreeMap::new();
    for owner in &snapshot.live_owners {
        if snapshot_owners.insert(owner.id, owner).is_some() {
            return Err(());
        }
        if owner.resources.is_empty() {
            return Err(());
        }
        let Some(replayed_owner) = replay.owners.get(&owner.id) else {
            return Err(());
        };
        if replayed_owner.released || replayed_owner.descriptor.as_ref() != Some(&owner.descriptor)
        {
            return Err(());
        }
    }

    // Every replayed active owner/resource must still be represented by the
    // complete live snapshot. A truncated or stale event stream is inconclusive.
    for (owner_id, owner) in &replay.owners {
        if owner.released {
            continue;
        }
        let Some(snapshot_owner) = snapshot_owners.get(owner_id) else {
            return Err(());
        };
        for ((resource_owner, resource_id), resource) in &replay.resources {
            if resource_owner != owner_id {
                continue;
            }
            if resource.released || !is_active_resource_state(resource.state) {
                return Err(());
            }
            let Some(snapshot_resource) = snapshot_owner.resources.get(resource_id) else {
                return Err(());
            };
            if snapshot_resource.state != resource.state
                || resource.descriptor.as_ref() != Some(&snapshot_resource.descriptor)
            {
                return Err(());
            }
        }
    }

    let mut result = Vec::new();
    for owner in &snapshot.live_owners {
        let replayed_owner = replay.owners.get(&owner.id).ok_or(())?;
        let Some(content) = replayed_owner
            .descriptor
            .as_ref()
            .and_then(|descriptor| descriptor.content)
        else {
            return Err(());
        };
        let Some(lane) = replayed_owner
            .descriptor
            .as_ref()
            .and_then(receipt_descriptor_lane)
        else {
            return Err(());
        };
        for resource in owner.resources.values() {
            if !is_active_resource_state(resource.state) {
                return Err(());
            }
            let replayed = replay.resources.get(&(owner.id, resource.id)).ok_or(())?;
            let Some(descriptor) = replayed.descriptor.as_ref() else {
                return Err(());
            };
            let Some(domain) = descriptor.domain else {
                return Err(());
            };
            let RuntimeReceiptMetric::Known(retained_bytes) = descriptor.retained else {
                return Err(());
            };
            result.push(HistoricalWeight {
                owner_id: owner.id,
                resource_id: resource.id,
                key: (
                    replayed_owner.descriptor.as_ref().ok_or(())?.component,
                    content,
                    lane,
                    descriptor.kind,
                    domain,
                ),
                retained_bytes,
            });
        }
    }
    if result.is_empty() {
        return Err(());
    }
    Ok(result)
}

fn validated_delta_membership(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
    delta: &RuntimeReceiptIdentityDelta,
) -> Result<
    (
        Vec<openasr_core::runtime_receipts::RuntimeOwnerId>,
        Vec<openasr_core::runtime_receipts::RuntimeResourceId>,
    ),
    (),
> {
    let (live_owner_ids, active_resource_ids) = receipt_identity_sets(snapshot)?;
    let retained_by_resource = live_retained_resource_metrics(snapshot)?;
    if !delta
        .owner_ids_added
        .iter()
        .all(|owner_id| live_owner_ids.contains(owner_id))
        || !delta
            .resource_ids_added
            .iter()
            .all(|resource_id| active_resource_ids.contains(resource_id))
        || !delta
            .offline_owned_retained_resource_ids
            .iter()
            .all(|resource_id| matches!(retained_by_resource.get(resource_id), Some(Some(_))))
    {
        return Err(());
    }
    let owner_ids = delta.owner_ids_added.clone();
    let resource_ids = delta
        .resource_ids_added
        .iter()
        .chain(delta.offline_owned_retained_resource_ids.iter())
        .copied()
        .collect();
    Ok((owner_ids, resource_ids))
}

#[derive(Debug, Clone)]
struct DeltaBoundWeightObservation<Owner, Resource, Key> {
    owner_id: Owner,
    resource_id: Resource,
    key: Key,
    retained_bytes: u64,
}

fn classify_delta_bound_weight_resources<Owner, Resource, Key>(
    resources: Vec<DeltaBoundWeightObservation<Owner, Resource, Key>>,
    delta_owner_ids: &[Owner],
    delta_resource_ids: &[Resource],
) -> HostOwnerAttribution
where
    Owner: Clone + PartialEq,
    Resource: PartialEq,
    Key: Clone + PartialEq,
{
    let total_resources = resources.len();
    let candidates = resources
        .into_iter()
        .filter(|resource| {
            delta_owner_ids.contains(&resource.owner_id)
                || delta_resource_ids.contains(&resource.resource_id)
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return HostOwnerAttribution::AttributionIncomplete;
    }
    let observations = candidates
        .iter()
        .map(|resource| WeightObservation {
            owner_id: resource.owner_id.clone(),
            key: resource.key.clone(),
            retained_bytes: resource.retained_bytes,
        })
        .collect::<Vec<_>>();
    let attribution =
        classify_equivalent_weight_resources(&observations, 5_090_000_000, 512 * 1024 * 1024);
    if attribution == HostOwnerAttribution::SupportedEquivalentDuplicatedWeights
        || candidates.len() == total_resources
    {
        attribution
    } else {
        HostOwnerAttribution::AttributionIncomplete
    }
}

fn evaluate_host_owner_attribution(
    snapshot: &openasr_core::runtime_receipts::RuntimeReceiptSnapshot,
    warmup_to_offline_delta: &RuntimeReceiptIdentityDelta,
) -> HostOwnerAttribution {
    use openasr_core::runtime_receipts::RuntimeReceiptAvailability;

    if !matches!(snapshot.availability, RuntimeReceiptAvailability::Available)
        || !snapshot.completeness.complete
        || !warmup_to_offline_delta.has_observable_change()
    {
        return HostOwnerAttribution::AttributionIncomplete;
    }
    let Ok(resources) = historical_weights(snapshot) else {
        return HostOwnerAttribution::AttributionIncomplete;
    };
    let Ok((delta_owner_ids, delta_resource_ids)) =
        validated_delta_membership(snapshot, warmup_to_offline_delta)
    else {
        return HostOwnerAttribution::AttributionIncomplete;
    };
    let causal_resources = resources
        .into_iter()
        .map(|resource| DeltaBoundWeightObservation {
            owner_id: resource.owner_id,
            resource_id: resource.resource_id,
            key: resource.key,
            retained_bytes: resource.retained_bytes,
        })
        .collect();
    classify_delta_bound_weight_resources(causal_resources, &delta_owner_ids, &delta_resource_ids)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FireRedCatalogIdentityProjection {
    model_id: String,
    model_family: String,
    adapter_id: String,
    architecture: String,
}

fn firered_llm_catalog_identity_projection(
    adapter: &openasr_core::NativeRuntimeModelAdapter,
    identity: &openasr_core::NativeRuntimeModelIdentity,
) -> FireRedCatalogIdentityProjection {
    FireRedCatalogIdentityProjection {
        model_id: identity.model_id.clone(),
        model_family: adapter.model_family().to_string(),
        adapter_id: adapter.adapter_id().to_string(),
        architecture: adapter
            .tensor_layout()
            .map(|layout| layout.name)
            .unwrap_or_default(),
    }
}

fn validate_firered_llm_catalog_identity(
    projection: &FireRedCatalogIdentityProjection,
) -> Result<(), String> {
    const EXPECTED_MODEL_FAMILY: &str = "firered2-llm";
    const EXPECTED_ADAPTER_ID: &str = "ggml-family-firered-llm-runtime-v1";
    const EXPECTED_ARCHITECTURE: &str = "firered-llm-conformer-adapter-qwen2";
    let expected = format!(
        "model family/model id '{EXPECTED_MODEL_FAMILY}', adapter '{EXPECTED_ADAPTER_ID}', architecture '{EXPECTED_ARCHITECTURE}'"
    );
    let actual = format!(
        "model_id='{}', model_family='{}', adapter='{}', architecture='{}'",
        projection.model_id,
        projection.model_family,
        projection.adapter_id,
        projection.architecture
    );
    if projection.model_id != EXPECTED_MODEL_FAMILY {
        return Err(format!(
            "expected {expected}; actual safe projection ({actual})"
        ));
    }
    let parsed = openasr_core::parse_model_ref(&projection.model_id).map_err(|error| {
        format!("expected {expected}; actual safe projection ({actual}); invalid model id: {error}")
    })?;
    if parsed.family != EXPECTED_MODEL_FAMILY
        || parsed.tag.is_some()
        || projection.model_family != EXPECTED_MODEL_FAMILY
        || projection.adapter_id != EXPECTED_ADAPTER_ID
        || projection.architecture != EXPECTED_ARCHITECTURE
    {
        return Err(format!(
            "expected {expected}; actual safe projection ({actual})"
        ));
    }
    Ok(())
}

fn attribution_report_dir(home_path: &std::path::Path) -> Result<std::path::PathBuf, String> {
    if let Some(raw) = std::env::var_os("OPENASR_RUNTIME_ATTRIBUTION_REPORT_DIR") {
        let path = std::path::PathBuf::from(raw);
        let metadata = fs::metadata(&path).map_err(|error| {
            format!("OPENASR_RUNTIME_ATTRIBUTION_REPORT_DIR is unreadable: {error}")
        })?;
        if !metadata.is_dir() {
            return Err(format!(
                "OPENASR_RUNTIME_ATTRIBUTION_REPORT_DIR must be an existing directory: {}",
                path.display()
            ));
        }
        return Ok(path);
    }
    let path = home_path.join("diagnostics").join("runtime-attribution");
    fs::create_dir_all(&path)
        .map_err(|error| format!("could not create diagnostic report directory: {error}"))?;
    Ok(path)
}

fn persist_attribution_report(
    report_dir: &std::path::Path,
    report: &HostOwnerAttributionReport,
) -> std::io::Result<std::path::PathBuf> {
    let report_path = report_dir.join("runtime-owner-attribution.json");
    let bytes = serde_json::to_vec_pretty(report).map_err(std::io::Error::other)?;
    let mut temporary = tempfile::NamedTempFile::new_in(report_dir)?;
    temporary.write_all(&bytes)?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(&report_path)
        .map_err(|error| error.error)?;
    Ok(report_path)
}

#[test]
fn firered_catalog_identity_rejects_aed_and_punctuation_projections() {
    let valid = FireRedCatalogIdentityProjection {
        model_id: "firered2-llm".to_string(),
        model_family: "firered2-llm".to_string(),
        adapter_id: "ggml-family-firered-llm-runtime-v1".to_string(),
        architecture: "firered-llm-conformer-adapter-qwen2".to_string(),
    };
    assert!(validate_firered_llm_catalog_identity(&valid).is_ok());
    for rejected in [
        "firered-aed-l-v2",
        "firered-punc",
        "not-firered",
        " firered2-llm",
        "firered2-llm ",
        "firered2-llm\n",
    ] {
        let mut projection = valid.clone();
        projection.model_id = rejected.to_string();
        let error = validate_firered_llm_catalog_identity(&projection).unwrap_err();
        assert!(error.contains("expected") && error.contains("actual safe projection"));
    }
}

#[test]
fn equivalent_weights_require_distinct_owner_ids() {
    let same_key = "firered-weights";
    let same_owner = vec![
        WeightObservation {
            owner_id: 7_u8,
            key: same_key,
            retained_bytes: 5_090_000_000,
        },
        WeightObservation {
            owner_id: 7_u8,
            key: same_key,
            retained_bytes: 5_090_000_001,
        },
    ];
    assert_eq!(
        classify_equivalent_weight_resources(&same_owner, 5_090_000_000, 512 * 1024 * 1024),
        HostOwnerAttribution::RejectedSingleOrNonEquivalentOwners
    );
    let distinct_owners = vec![
        WeightObservation {
            owner_id: 7_u8,
            key: same_key,
            retained_bytes: 5_090_000_000,
        },
        WeightObservation {
            owner_id: 8_u8,
            key: same_key,
            retained_bytes: 5_090_000_001,
        },
    ];
    assert_eq!(
        classify_equivalent_weight_resources(&distinct_owners, 5_090_000_000, 512 * 1024 * 1024),
        HostOwnerAttribution::SupportedEquivalentDuplicatedWeights
    );
}

#[test]
fn cross_owner_equivalence_wins_over_same_owner_pair() {
    let resources = vec![
        WeightObservation {
            owner_id: 1_u8,
            key: "same",
            retained_bytes: 5_090_000_000,
        },
        WeightObservation {
            owner_id: 1_u8,
            key: "same",
            retained_bytes: 5_090_000_001,
        },
        WeightObservation {
            owner_id: 2_u8,
            key: "same",
            retained_bytes: 5_090_000_002,
        },
    ];
    assert_eq!(
        classify_equivalent_weight_resources(&resources, 5_090_000_000, 512 * 1024 * 1024),
        HostOwnerAttribution::SupportedEquivalentDuplicatedWeights
    );
}

#[test]
fn resource_identity_collisions_and_scope_mismatches_are_inconclusive() {
    use openasr_core::runtime_receipts::{RuntimeOwnerId, RuntimeResourceId};

    let scope_id = empty_runtime_receipt_snapshot().scope_id;
    let owner_one = RuntimeOwnerId {
        scope_id,
        ordinal: 1,
    };
    let owner_two = RuntimeOwnerId {
        scope_id,
        ordinal: 2,
    };
    let resource_one = RuntimeResourceId {
        scope_id,
        ordinal: 1,
    };
    let resource_two = RuntimeResourceId {
        scope_id,
        ordinal: 2,
    };

    let assert_inconclusive = |result: Result<(), ()>| {
        assert_eq!(
            result.map_or(HostOwnerAttribution::AttributionIncomplete, |_| {
                HostOwnerAttribution::SupportedEquivalentDuplicatedWeights
            },),
            HostOwnerAttribution::AttributionIncomplete
        );
    };

    assert_inconclusive(validate_resource_identity_projection(
        scope_id,
        [owner_one, owner_two],
        [
            (owner_one, resource_one, resource_one),
            (owner_two, resource_one, resource_one),
        ],
    ));
    assert_inconclusive(validate_resource_identity_projection(
        scope_id,
        [owner_one],
        [(owner_one, resource_two, resource_one)],
    ));

    let other_scope = empty_runtime_receipt_snapshot().scope_id;
    assert_inconclusive(validate_resource_identity_projection(
        scope_id,
        [RuntimeOwnerId {
            scope_id: other_scope,
            ordinal: owner_one.ordinal,
        }],
        std::iter::empty(),
    ));

    let mut event_scope_snapshot = empty_runtime_receipt_snapshot();
    event_scope_snapshot.events = vec![
        openasr_core::runtime_receipts::RuntimeReceiptEvent::OwnerReleased {
            owner_id: owner_one,
            attempt_id: None,
            request_attempt_id: None,
        },
    ];
    assert_inconclusive(receipt_identity_sets(&event_scope_snapshot).map(|_| ()));

    let before = empty_runtime_receipt_snapshot();
    let after = empty_runtime_receipt_snapshot();
    assert!(receipt_identity_delta(&before, &after).is_err());
}

#[test]
fn event_count_without_active_or_retained_evidence_is_inconclusive() {
    let empty = empty_runtime_receipt_snapshot();
    let delta = RuntimeReceiptIdentityDelta {
        owner_ids_added: Vec::new(),
        owner_ids_removed: Vec::new(),
        resource_ids_added: Vec::new(),
        resource_ids_removed: Vec::new(),
        offline_owned_retained_resource_ids: Vec::new(),
        event_count_before: 0,
        event_count_after: 1,
    };
    assert!(!delta.has_observable_change());
    assert_eq!(
        evaluate_host_owner_attribution(&empty, &delta),
        HostOwnerAttribution::AttributionIncomplete
    );

    let with_retained_evidence = RuntimeReceiptIdentityDelta {
        offline_owned_retained_resource_ids: vec![
            openasr_core::runtime_receipts::RuntimeResourceId {
                scope_id: empty.scope_id,
                ordinal: 1,
            },
        ],
        ..delta
    };
    assert!(with_retained_evidence.has_observable_change());
    assert_eq!(
        evaluate_host_owner_attribution(&empty, &with_retained_evidence),
        HostOwnerAttribution::AttributionIncomplete
    );
}

#[test]
fn unrelated_retained_delta_cannot_promote_old_equivalent_pair() {
    let resources = vec![
        DeltaBoundWeightObservation {
            owner_id: 1_u8,
            resource_id: 11_u8,
            key: "same",
            retained_bytes: 5_090_000_000,
        },
        DeltaBoundWeightObservation {
            owner_id: 2_u8,
            resource_id: 22_u8,
            key: "same",
            retained_bytes: 5_090_000_001,
        },
        DeltaBoundWeightObservation {
            owner_id: 3_u8,
            resource_id: 33_u8,
            key: "unrelated",
            retained_bytes: 5_090_000_002,
        },
    ];
    assert_eq!(
        classify_delta_bound_weight_resources(resources.clone(), &[], &[33_u8]),
        HostOwnerAttribution::AttributionIncomplete
    );
    assert_eq!(
        classify_delta_bound_weight_resources(resources, &[], &[11_u8, 22_u8]),
        HostOwnerAttribution::SupportedEquivalentDuplicatedWeights
    );
}

#[test]
fn lifecycle_replay_rejects_unknown_and_tracks_release_coverage() {
    use openasr_core::runtime_receipts::{RuntimeOwnerId, RuntimeResourceId, RuntimeResourceState};

    let scope_id = empty_runtime_receipt_snapshot().scope_id;
    let owner_id = RuntimeOwnerId {
        scope_id,
        ordinal: 1,
    };
    let resource_id = RuntimeResourceId {
        scope_id,
        ordinal: 1,
    };
    assert!(
        replay_receipt_lifecycle([ReceiptLifecycleEvent::OwnerReleased { owner_id },]).is_err()
    );
    assert!(
        replay_receipt_lifecycle([
            ReceiptLifecycleEvent::OwnerCreated {
                owner_id,
                descriptor: None,
            },
            ReceiptLifecycleEvent::ResourceReleased {
                owner_id,
                resource_id,
            },
        ])
        .is_err()
    );

    let assert_inconclusive = |result: Result<ReplayedReceiptLifecycle, ()>| {
        assert_eq!(
            result.map_or(HostOwnerAttribution::AttributionIncomplete, |_| {
                HostOwnerAttribution::SupportedEquivalentDuplicatedWeights
            },),
            HostOwnerAttribution::AttributionIncomplete
        );
    };
    assert_inconclusive(replay_receipt_lifecycle([
        ReceiptLifecycleEvent::OwnerCreated {
            owner_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceAcquired {
            owner_id,
            resource_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Reconciled,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Reserved,
            descriptor: None,
        },
    ]));
    assert_inconclusive(replay_receipt_lifecycle([
        ReceiptLifecycleEvent::OwnerCreated {
            owner_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceAcquired {
            owner_id,
            resource_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Quarantined,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Committed,
            descriptor: None,
        },
    ]));
    assert_inconclusive(replay_receipt_lifecycle([
        ReceiptLifecycleEvent::OwnerCreated {
            owner_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceAcquired {
            owner_id,
            resource_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Reserved,
            descriptor: None,
        },
    ]));
    assert_inconclusive(replay_receipt_lifecycle([
        ReceiptLifecycleEvent::OwnerCreated {
            owner_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceAcquired {
            owner_id,
            resource_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Released,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Committed,
            descriptor: None,
        },
    ]));

    let replay = replay_receipt_lifecycle([
        ReceiptLifecycleEvent::OwnerCreated {
            owner_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceAcquired {
            owner_id,
            resource_id,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Reconciled,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceStateChanged {
            owner_id,
            resource_id,
            state: RuntimeResourceState::Committed,
            descriptor: None,
        },
        ReceiptLifecycleEvent::ResourceReleased {
            owner_id,
            resource_id,
        },
        ReceiptLifecycleEvent::OwnerReleased { owner_id },
    ])
    .expect("valid owner/resource release lifecycle");
    assert!(replay.saw_release);
    assert!(replay.resources[&(owner_id, resource_id)].released);
    assert!(replay.owners[&owner_id].released);

    let mut released_snapshot = empty_runtime_receipt_snapshot();
    let released_owner_id = RuntimeOwnerId {
        scope_id: released_snapshot.scope_id,
        ordinal: 1,
    };
    let released_resource_id = RuntimeResourceId {
        scope_id: released_snapshot.scope_id,
        ordinal: 1,
    };
    released_snapshot.events = vec![
        openasr_core::runtime_receipts::RuntimeReceiptEvent::OwnerReleased {
            owner_id: released_owner_id,
            attempt_id: None,
            request_attempt_id: None,
        },
        openasr_core::runtime_receipts::RuntimeReceiptEvent::ResourceReleased {
            owner_id: released_owner_id,
            resource_id: released_resource_id,
            attempt_id: None,
            request_attempt_id: None,
        },
    ];
    let released_identity_sets = receipt_identity_sets(&released_snapshot).unwrap();
    assert!(released_identity_sets.0.is_empty());
    assert!(released_identity_sets.1.is_empty());
    assert!(historical_weights(&released_snapshot).is_err());
}

#[test]
fn missing_live_snapshot_coverage_is_inconclusive() {
    let empty = empty_runtime_receipt_snapshot();
    let delta = RuntimeReceiptIdentityDelta {
        owner_ids_added: vec![openasr_core::runtime_receipts::RuntimeOwnerId {
            scope_id: empty.scope_id,
            ordinal: 1,
        }],
        owner_ids_removed: Vec::new(),
        resource_ids_added: Vec::new(),
        resource_ids_removed: Vec::new(),
        offline_owned_retained_resource_ids: Vec::new(),
        event_count_before: 0,
        event_count_after: 1,
    };
    assert_eq!(
        evaluate_host_owner_attribution(&empty, &delta),
        HostOwnerAttribution::AttributionIncomplete
    );
}
#[test]
fn attribution_report_persists_atomically_in_requested_directory() {
    let temp = tempfile::tempdir().unwrap();
    let report = HostOwnerAttributionReport {
        schema: openasr_core::runtime_receipts::RUNTIME_RECEIPT_SCHEMA,
        pack_path: "<redacted>",
        pack_sha256: "deadbeef".to_string(),
        model_id: "firered2-llm".to_string(),
        requested_backend: "cpu".to_string(),
        requested_target: "Cpu".to_string(),
        observed_providers: vec!["cpu".to_string()],
        attribution: HostOwnerAttribution::AttributionIncomplete,
        warmup_to_offline_delta: RuntimeReceiptIdentityDelta {
            owner_ids_added: Vec::new(),
            owner_ids_removed: Vec::new(),
            resource_ids_added: Vec::new(),
            resource_ids_removed: Vec::new(),
            offline_owned_retained_resource_ids: Vec::new(),
            event_count_before: 1,
            event_count_after: 2,
        },
        baseline: empty_runtime_receipt_snapshot(),
        after_startup_warmup: empty_runtime_receipt_snapshot(),
        after_offline_transcribe: empty_runtime_receipt_snapshot(),
    };
    let path = persist_attribution_report(temp.path(), &report).unwrap();
    assert!(path.is_file());
    let contents = fs::read_to_string(&path).unwrap();
    assert!(contents.contains("warmup_to_offline_delta"));
    assert!(contents.contains("<redacted>"));
    assert!(contents.contains("deadbeef"));
    assert!(!contents.contains("/private/"));
}

fn empty_runtime_receipt_snapshot() -> openasr_core::runtime_receipts::RuntimeReceiptSnapshot {
    openasr_core::NativeExecutionServices::for_local_process()
        .expect("test receipt service root")
        .runtime_receipts()
        .snapshot()
}

/// Host-local Phase-0 incident harness. It intentionally uses one injected
/// service root for startup warm-up and offline transcription, then records the
/// v1 receipt snapshot plus a strong pack identity under an isolated home.
#[tokio::test]
#[ignore = "host-local: set OPENASR_FIRERED_LLM_PACK and OPENASR_GGML_BACKEND=cpu|metal|vulkan"]
async fn firered_llm_owner_attribution_host_local_phase0() {
    let pack_path = match openasr_core::testing::external_test_fixture_path(
        "OPENASR_FIRERED_LLM_PACK",
        "FireRed2 LLM .oasr pack",
    ) {
        Ok(path) => path,
        Err(skip) => {
            eprintln!("SKIP: {skip}");
            return;
        }
    };
    let audio_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav");
    if !audio_path.is_file() {
        eprintln!("SKIP: missing real audio fixture {}", audio_path.display());
        return;
    }

    let requested_backend = match std::env::var("OPENASR_GGML_BACKEND").as_deref() {
        Ok("cpu") | Ok("metal") | Ok("vulkan") => std::env::var("OPENASR_GGML_BACKEND").unwrap(),
        Ok(other) => panic!("unsupported OPENASR_GGML_BACKEND={other}; use cpu, metal, or vulkan"),
        Err(_) => {
            eprintln!("SKIP: OPENASR_GGML_BACKEND must explicitly select cpu, metal, or vulkan");
            return;
        }
    };
    let target = if requested_backend == "cpu" {
        openasr_core::ExecutionTarget::Cpu
    } else {
        openasr_core::ExecutionTarget::Accelerated
    };
    let route = resolve_execution_route_for_target(Some(target.clone()))
        .expect("explicit target route resolution must not fail");
    if target == openasr_core::ExecutionTarget::Accelerated && route.is_none() {
        eprintln!("SKIP: requested accelerated provider is unavailable on this host");
        return;
    }
    if let Some(route) = route.as_ref()
        && route.provider.as_str() != requested_backend
    {
        eprintln!(
            "SKIP: requested provider {requested_backend} resolved to {}",
            route.provider.as_str()
        );
        return;
    }

    let pack_sha256 = hash_file_sha256(&pack_path).expect("hash real FireRed pack");
    let adapter = validate_native_runtime_pack(&pack_path)
        .expect("OPENASR_FIRERED_LLM_PACK must be a valid native runtime pack");
    let identity = adapter
        .verified_runtime_model_identity(None)
        .expect("validated pack must expose a verified model identity");
    let identity_projection = firered_llm_catalog_identity_projection(&adapter, &identity);
    if let Err(error) = validate_firered_llm_catalog_identity(&identity_projection) {
        panic!("OPENASR_FIRERED_LLM_PACK rejected: {error}");
    }

    // Keep the harness isolated from a contributor's real home, but deliberately
    // retain the generated home so the default report is reviewable after exit.
    let home_path = tempfile::tempdir()
        .expect("create isolated OPENASR_HOME")
        .keep();
    let _home_guard = EnvVarGuard::set("OPENASR_HOME", &home_path);
    let _backend_guard = EnvVarGuard::set("OPENASR_GGML_BACKEND", &requested_backend);
    let mut preferences = openasr_core::config::load_config_document(&home_path).unwrap();
    preferences.preferences.execution_target = target.clone();
    openasr_core::config::save_config_document(&home_path, &preferences).unwrap();

    let services = std::sync::Arc::new(
        openasr_core::NativeExecutionServices::for_local_process()
            .expect("isolated native execution service root must construct"),
    );
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::with_execution_services(
            NonZeroUsize::new(1).unwrap(),
            std::sync::Arc::clone(&services),
        ),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(pack_path.clone()).into(),
    };
    let baseline = services.runtime_receipts().snapshot();
    assert!(matches!(
        baseline.availability,
        openasr_core::runtime_receipts::RuntimeReceiptAvailability::Available
    ));
    assert!(baseline.completeness.complete);

    warm_up_default_native_streaming_worker(runtime.clone())
        .await
        .expect("startup warm-up must complete");
    let after_startup_warmup = services.runtime_receipts().snapshot();
    assert!(after_startup_warmup.completeness.complete);
    let startup_lanes = receipt_lanes(&after_startup_warmup);
    assert!(
        !startup_lanes.is_empty(),
        "startup warm-up must emit an actual execution lane receipt"
    );

    let mut request =
        openasr_core::TranscriptionRequest::new(audio_path, identity.model_id.clone());
    request.model_pack_path = Some(pack_path.clone());
    request.execution_target = Some(target.clone());
    let transcription = transcribe_with_runtime(
        runtime,
        request,
        std::sync::Arc::new(openasr_core::RequestExecutionContext::uncancellable(
            "host-local owner attribution",
        )),
    )
    .await
    .expect("validated FireRed pack must transcribe the real fixture offline");
    assert!(!transcription.text.trim().is_empty());
    let after_offline_transcribe = services.runtime_receipts().snapshot();
    assert_eq!(
        after_offline_transcribe.schema,
        openasr_core::runtime_receipts::RUNTIME_RECEIPT_SCHEMA
    );
    assert!(after_offline_transcribe.completeness.complete);
    assert!(
        after_offline_transcribe.events.iter().any(|event| matches!(
            event,
            openasr_core::runtime_receipts::RuntimeReceiptEvent::OwnerCreated { .. }
        )),
        "receipt lifecycle must include owner creation"
    );
    assert!(
        after_offline_transcribe.events.iter().any(|event| matches!(
            event,
            openasr_core::runtime_receipts::RuntimeReceiptEvent::ResourceAcquired { .. }
        )),
        "receipt lifecycle must include resource acquisition"
    );

    let observed_providers = receipt_provider_names(&after_offline_transcribe);
    assert!(
        !observed_providers.is_empty(),
        "receipt must report the actual execution provider"
    );
    assert_eq!(
        receipt_lanes(&after_offline_transcribe),
        startup_lanes,
        "startup warm-up and offline transcription must use the same exact receipt lane"
    );
    if requested_backend == "cpu" {
        assert_eq!(observed_providers, vec!["cpu"]);
    } else {
        assert_eq!(observed_providers, vec![requested_backend.clone()]);
    }

    let Ok(warmup_to_offline_delta) =
        receipt_identity_delta(&after_startup_warmup, &after_offline_transcribe)
    else {
        eprintln!("SKIP: runtime receipt identity scope or resource invariant failed");
        return;
    };
    assert!(
        warmup_to_offline_delta.has_observable_change(),
        "warmup->offline receipt delta must contain an observable owner/resource/retained change"
    );
    let report = HostOwnerAttributionReport {
        schema: after_offline_transcribe.schema,
        pack_path: "<redacted>",
        pack_sha256,
        model_id: identity.model_id,
        requested_backend,
        requested_target: format!("{target:?}"),
        observed_providers,
        attribution: evaluate_host_owner_attribution(
            &after_offline_transcribe,
            &warmup_to_offline_delta,
        ),
        warmup_to_offline_delta,
        baseline,
        after_startup_warmup,
        after_offline_transcribe,
    };
    let report_dir = attribution_report_dir(&home_path).expect("resolve safe report directory");
    let report_path = persist_attribution_report(&report_dir, &report)
        .expect("persist attribution report atomically");
    eprintln!("owner attribution report: {}", report_path.display());
}

/// SSOT 13: a pending idle switch must reject realtime session.start, including
/// the operator-local socket (caller_is_operator = true).
///
/// If correct: error event carries PENDING_IDLE_SWITCH_MESSAGE and no
/// controller is installed. Otherwise Y: session starts while a switch waits.
#[tokio::test]
async fn ssot_13_pending_idle_switch_rejects_realtime_and_operator_local() {
    let _openasr_device = isolate_openasr_device();
    let runtime = ServerRuntime::default();
    runtime
        .native_execution
        .remote_policy()
        .request_idle_switch("whisper-base:q4");

    for (caller_is_operator, pairing_device_id, remote_compute_client) in [
        (false, Some("device-a".to_string()), true),
        (true, None, false),
    ] {
        let (event_sender, mut event_receiver) = mpsc::channel(8);
        let mut session = WsSession::new_with_remote_identity(
            runtime.clone(),
            test_distribution(),
            event_sender,
            false,
            pairing_device_id,
            caller_is_operator,
            remote_compute_client,
        );
        assert!(
            session
                .start_session(StartSession {
                    model: Some("whisper-large-v3-turbo".to_string()),
                    source_name: Some("Live".to_string()),
                    ..StartSession::default()
                })
                .await
                .is_err()
        );
        assert!(session.controller.is_none());
        let event = event_receiver.recv().await.expect("pending-switch error");
        assert_eq!(event.event_type, "error");
        match event.event {
            RealtimeEvent::Error(RealtimeErrorEvent { message, .. }) => {
                assert_eq!(message, crate::PENDING_IDLE_SWITCH_MESSAGE);
            }
            other => panic!("expected pending idle switch error, got {other:?}"),
        }
    }
}

/// SSOT 10: live / dictation / meeting must fail immediately when the server is
/// busy, not queue. If correct: SERVER_BUSY_MESSAGE. Otherwise Y: session.start
/// succeeds or waits.
#[tokio::test]
async fn ssot_10_busy_realtime_live_dictation_meeting_fail_immediately() {
    let _openasr_device = isolate_openasr_device();
    let runtime = ServerRuntime::default();
    runtime.native_execution.remote_policy().hold_realtime(
        "rt_ws_occupied",
        Arc::new(openasr_core::TranscriptionControl::new()),
        Some("device-a".to_string()),
    );
    for source_name in ["Live", "Dictation", "Meeting"] {
        let (event_sender, mut event_receiver) = mpsc::channel(8);
        let mut session = WsSession::new_with_remote_identity(
            runtime.clone(),
            test_distribution(),
            event_sender,
            false,
            Some("device-b".to_string()),
            false,
            true,
        );
        assert!(
            session
                .start_session(StartSession {
                    model: Some("whisper-large-v3-turbo".to_string()),
                    source_name: Some(source_name.to_string()),
                    ..StartSession::default()
                })
                .await
                .is_err()
        );
        let event = event_receiver.recv().await.expect("busy error");
        match event.event {
            RealtimeEvent::Error(RealtimeErrorEvent { message, .. }) => {
                assert_eq!(message, crate::SERVER_BUSY_MESSAGE);
                assert!(
                    !message.contains("device-a"),
                    "busy realtime error must not disclose the occupying device: {message}"
                );
            }
            other => panic!("expected busy error for {source_name}, got {other:?}"),
        }
    }
}

/// SSOT 7: dictation must not request or compute speakers. If correct:
/// diarize=true on a Dictation session.start is rejected and no diarizer is
/// built. Otherwise Y: streaming_diarizer is constructed and labels SPEAKER_00.
#[tokio::test]
async fn ssot_7_dictation_session_rejects_anonymous_speakers() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new_with_remote_identity(
        ServerRuntime::default(),
        test_distribution(),
        event_sender,
        false,
        Some("device-a".to_string()),
        false,
        true,
    );
    let result = session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            source_name: Some("Dictation".to_string()),
            diarize: Some(true),
            voice_id: Some(false),
            ..StartSession::default()
        })
        .await;
    assert!(
        result.is_err(),
        "dictation must not compute speakers even if the client sends diarize=true"
    );
    assert!(
        session.streaming_diarizer.is_none(),
        "dictation must not construct the anonymous diarizer"
    );
    let event = event_receiver
        .recv()
        .await
        .expect("dictation speaker error");
    assert_eq!(event.event_type, "error");
}

/// SSOT 7: Live and Meeting may still request anonymous speakers. Dictation is
/// the fail-closed exception; a blanket diarize rejection would break this.
#[tokio::test]
async fn live_and_meeting_sessions_accept_anonymous_speakers() {
    let _openasr_device = isolate_openasr_device();
    for source_name in ["Live", "Meeting"] {
        let (event_sender, _event_receiver) = mpsc::channel(8);
        let mut session = WsSession::new_with_remote_identity(
            ServerRuntime::default(),
            test_distribution(),
            event_sender,
            false,
            Some("device-a".to_string()),
            false,
            true,
        );
        let result = session
            .start_session(StartSession {
                model: Some("whisper-large-v3-turbo".to_string()),
                source_name: Some(source_name.to_string()),
                diarize: Some(true),
                voice_id: Some(false),
                ..StartSession::default()
            })
            .await;
        assert!(
            result.is_ok(),
            "{source_name} must still admit anonymous speakers: {result:?}"
        );
        assert!(
            session.streaming_diarizer.is_some(),
            "{source_name} must construct the anonymous diarizer"
        );
    }
}

#[tokio::test]
async fn dictation_speaker_refusal_names_dictation() {
    let _openasr_device = isolate_openasr_device();
    let (event_sender, mut event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new_with_remote_identity(
        ServerRuntime::default(),
        test_distribution(),
        event_sender,
        false,
        Some("device-a".to_string()),
        false,
        true,
    );
    let _ = session
        .start_session(StartSession {
            model: Some("whisper-large-v3-turbo".to_string()),
            source_name: Some("Dictation".to_string()),
            diarize: Some(true),
            voice_id: Some(false),
            ..StartSession::default()
        })
        .await;
    let event = event_receiver
        .recv()
        .await
        .expect("dictation speaker error");
    match event.event {
        RealtimeEvent::Error(RealtimeErrorEvent { message, .. }) => {
            assert!(
                message.contains("Dictation"),
                "dictation speaker refusal must be distinguishable: {message}"
            );
        }
        other => panic!("expected dictation speaker error, got {other:?}"),
    }
}

/// SSOT 23: a transport close holds the session; a second device must not
/// resume it or observe the first device id. Decode-error finish must not
/// leave a held slot that blocks later work.
#[tokio::test]
async fn ssot_23_held_realtime_second_device_and_decode_error_do_not_leak() {
    let _openasr_device = isolate_openasr_device();
    let runtime = ServerRuntime::default();
    runtime
        .native_execution
        .remote_policy()
        .set_reconnect_grace(Duration::from_secs(30));
    let (event_sender, _event_receiver) = mpsc::channel(8);
    let mut session = WsSession::new_with_remote_identity(
        runtime.clone(),
        test_distribution(),
        event_sender,
        false,
        Some("device-a".to_string()),
        false,
        true,
    );
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "test_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::StartAudio, timestamp_now())
        .unwrap();
    session.controller = Some(controller);
    let session_id = session.session_id.0.clone();
    session.finish("transport_closed", true).await.unwrap();
    assert!(runtime.native_execution.remote_policy().has_held_realtime());

    let (event_sender2, mut event_receiver2) = mpsc::channel(8);
    let mut other = WsSession::new_with_remote_identity(
        runtime.clone(),
        test_distribution(),
        event_sender2,
        false,
        Some("device-b".to_string()),
        false,
        true,
    );
    assert!(
        other
            .start_session(StartSession {
                session_id: Some(session_id.clone()),
                ..StartSession::default()
            })
            .await
            .is_err()
    );
    let denied = event_receiver2.recv().await.expect("deny event");
    match denied.event {
        RealtimeEvent::Error(RealtimeErrorEvent { message, .. }) => {
            assert!(
                !message.contains("device-a"),
                "resume denial must not disclose the holding device: {message}"
            );
        }
        other => panic!("expected error event, got {other:?}"),
    }

    // Decode/backend failure must not park a session (hold_realtime is skipped
    // when backend_failed). A later Live start from the same device must be
    // able to start once the held reconnect session is expired/resumed.
    let (event_sender3, _event_receiver3) = mpsc::channel(8);
    let mut failed = WsSession::new_with_remote_identity(
        runtime.clone(),
        test_distribution(),
        event_sender3,
        false,
        Some("device-c".to_string()),
        false,
        true,
    );
    failed.backend_failed = true;
    let mut controller = RealtimeSessionController::new(RealtimeSessionConfig::new(
        "failed_session",
        "whisper-large-v3-turbo",
        timestamp_now(),
    ))
    .unwrap();
    controller
        .lifecycle(RealtimeLifecycleAction::Configure, timestamp_now())
        .unwrap();
    failed.controller = Some(controller);
    let _ = failed.finish("transport_closed", true).await;
    assert!(
        runtime.native_execution.remote_policy().has_held_realtime(),
        "the original device-a hold must still be the only held session"
    );
    assert_eq!(
        runtime
            .native_execution
            .remote_policy()
            .expire_held_realtime(std::time::SystemTime::UNIX_EPOCH)
            .len(),
        1,
        "a backend-failed finish must not park a second held session"
    );
}

#[tokio::test]
async fn nemotron_segmenter_rejects_incompatible_sessions_before_audio() {
    let _device = isolate_openasr_device();
    let temp = tempfile::tempdir().unwrap();
    let model = "moonshine-speaker-lifecycle-test";
    let pack = temp.path().join("moonshine-speaker-lifecycle-test.oasr");
    write_moonshine_streaming_fixture_pack(&pack, model);
    for (on, remote, selector, reason) in [
        (false, false, "nemotron-3-diarization", "diarize=true"),
        (
            true,
            false,
            "nemotron-3-diarization",
            "Nemotron streaming ASR",
        ),
        (true, false, "segmentation_3_0", "speaker_segmenter"),
        (true, true, "nemotron-3-diarization", "Remote compute"),
    ] {
        let runtime = ServerRuntime {
            backend: openasr_core::BackendKind::Native,
            native_execution: NativeExecutionSupervisor::default(),
            ffmpeg_bin: None,
            ffmpeg_bin_explicit: false,
            model_pack_path: Some(pack.clone()).into(),
        };
        let (tx, mut rx) = mpsc::channel(16);
        let mut ws = WsSession::new(runtime, test_distribution(), tx);
        ws.remote_compute_client = remote;
        let start = serde_json::json!({"type":"session.start","session":{
            "model":model,"diarize":on,"speaker_segmenter":selector
        }});
        let _ = ws.handle_text(&start.to_string()).await;
        let event = rx.try_recv().expect("startup error");
        assert!(
            matches!(&event.event, RealtimeEvent::Error(e)
            if e.code == RealtimeErrorCode::StartupConfigError && e.message.contains(reason)),
            "{event:?}"
        );
        assert!(!ws.is_native_streaming());
        assert!(ws.streaming_diarizer.is_none());
        assert!(ws.controller.is_none());
    }
}

/// Four alternating 3.6 s passages (A/B/A/B), mono 16 kHz signed PCM16 LE.
/// Supply the local ASR pack and OPENASR_NEMOTRON_PACK alongside the fixture.
#[tokio::test]
#[ignore = "requires both Nemotron packs and OPENASR_ABAB_PCM"]
async fn nemotron_native_session_labels_alternating_final_turns() {
    let _device = isolate_openasr_device();
    let runtime = ServerRuntime {
        backend: openasr_core::BackendKind::Native,
        native_execution: NativeExecutionSupervisor::default(),
        ffmpeg_bin: None,
        ffmpeg_bin_explicit: false,
        model_pack_path: Some(required_env_path("OPENASR_NATIVE_STREAMING_SMOKE_PACK")).into(),
    };
    let (tx, mut rx) = mpsc::channel(2048);
    let mut ws = WsSession::new(runtime, test_distribution(), tx);
    let start = serde_json::json!({"type":"session.start","session":{
        "model":"nemotron-streaming", "partial_results":true,
        "punctuate":false, "inference_threads":4,
        "diarize":true, "speaker_segmenter":"nemotron-3-diarization",
        "vad":{"engine":"energy","speech_start_ms":40,"speech_stop_ms":400,
               "pre_roll_ms":320,"energy_threshold":0.003}
    }});
    if ws.handle_text(&start.to_string()).await.is_err() {
        panic!("session startup failed: {:?}", rx.try_recv());
    }
    ws.required_stage_readiness.ensure_audio_ready().unwrap();
    let data = std::fs::read(required_env_path("OPENASR_ABAB_PCM")).unwrap();
    assert_eq!(data.len(), 4 * 180 * 640);
    for (i, turn) in data.chunks(180 * 640).enumerate() {
        let gap = if i == 3 { 0 } else { 35 };
        for frame in turn
            .chunks(640)
            .chain(std::iter::repeat_n(&[0u8; 640][..], gap))
        {
            ws.handle_binary(frame).await.unwrap();
            ws.drain_native_streaming_outcomes().await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    ws.finish("client_closed", true).await.unwrap();
    let mut labels = Vec::new();
    while let Ok(event) = rx.try_recv() {
        match event.event {
            RealtimeEvent::Error(e) => panic!("{e:?}"),
            RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(e)) if !e.text.is_empty() => {
                eprintln!("final {} {} {:?}", e.start_ms, e.end_ms, e.speaker);
                labels.push(e.speaker.unwrap());
            }
            RealtimeEvent::Transcript(RealtimeTranscriptEvent::Revision(e))
                if e.is_final && !e.text.is_empty() =>
            {
                eprintln!("revision {} {} {:?}", e.start_ms, e.end_ms, e.speaker);
                labels.push(e.speaker.unwrap());
            }
            _ => {}
        }
    }
    assert_eq!(
        labels,
        ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]
    );
}
