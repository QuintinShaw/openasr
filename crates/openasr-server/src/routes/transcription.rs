//! HTTP transcription/translation handlers and all supporting helpers.
//! Pure code-motion from `lib.rs`; shared crate-root items come via `use crate::*`.

use std::{
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
    time::{Duration, Instant, SystemTime},
};

use axum::http::HeaderValue;

use openasr_core::config::load_config_document;
use openasr_core::realtime::history::{
    DaemonHistoryKind, DaemonHistoryProvenance, DaemonHistoryRecord, DaemonHistoryStore,
};
use openasr_core::{
    AudioPreparationOptions, BackendKind, CatalogError, ExecutionTarget, LongFormMode,
    LongFormOptions, ModelResolutionError, NativeAsrError, NativeAsrExecutor,
    NativeAsrHardwareTarget, NativeAsrOfflineRequest, NativeBackendExecutor,
    NativeRuntimeModelIdSource, PhraseBiasConfig, ResponseFormat, RuntimeModelResolutionError,
    Transcription, TranscriptionInput, TranscriptionRequest, TranscriptionTask,
    add_segment_word_timestamps, align_plain_transcript_to_audio, config::MAX_INFERENCE_THREADS,
    load_native_wav_16khz_mono_f32_v0, native_runtime_model_adapter_for_path, parse_model_ref,
    prepare_audio_input, refine_existing_transcription_timeline, render_transcription,
    resolve_runtime_model_ref, runtime_registry,
};

use crate::*;

const REQUEST_ATTEMPT_HEADER: &str = "x-openasr-request-attempt";

fn request_attempt_from_headers(
    headers: &HeaderMap,
) -> Result<openasr_core::RequestAttemptId, ApiError> {
    match headers.get(REQUEST_ATTEMPT_HEADER) {
        Some(value) => {
            let value = value.to_str().map_err(|_| {
                ApiError::BadRequest(
                    "x-openasr-request-attempt must be ASCII lowercase hexadecimal".to_string(),
                )
            })?;
            openasr_core::RequestAttemptId::parse(value)
                .map_err(|error| ApiError::BadRequest(error.to_string()))
        }
        None => openasr_core::RequestAttemptId::generate().map_err(|_| {
            ApiError::RequestAttemptIdentity(
                "Could not allocate a request attempt identity".to_string(),
            )
        }),
    }
}

fn request_server_timing_header(
    snapshot: &openasr_core::NativeExecutionReceiptSnapshot,
) -> Option<HeaderValue> {
    let mut entries = Vec::new();
    for (phase, wire_name) in [
        (
            openasr_core::RequestExecutionPhase::UploadIngest,
            "upload_ingest",
        ),
        (
            openasr_core::RequestExecutionPhase::DecodeNormalize,
            "decode_normalize",
        ),
        (
            openasr_core::RequestExecutionPhase::AdmissionWait,
            "admission_wait",
        ),
        (openasr_core::RequestExecutionPhase::Compute, "compute"),
    ] {
        if let Some(micros) = snapshot.phase_duration_micros.get(&phase) {
            entries.push(format!("{wire_name};dur={:.3}", *micros as f64 / 1_000.0));
        }
    }
    (!entries.is_empty())
        .then(|| HeaderValue::from_str(&entries.join(", ")).ok())
        .flatten()
}

fn attach_request_attempt_header(
    response: &mut Response,
    attempt_id: openasr_core::RequestAttemptId,
) {
    response.headers_mut().insert(
        REQUEST_ATTEMPT_HEADER,
        HeaderValue::from_str(&attempt_id.to_string())
            .expect("request attempt id is a valid HTTP header"),
    );
}

#[cfg(test)]
mod request_attempt_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn request_attempt_header_is_exact_or_server_minted() {
        let mut headers = HeaderMap::new();
        let minted = request_attempt_from_headers(&headers).unwrap();
        assert_eq!(minted.to_string().len(), 32);
        assert_ne!(minted, request_attempt_from_headers(&headers).unwrap());

        headers.insert(
            REQUEST_ATTEMPT_HEADER,
            HeaderValue::from_static("00112233445566778899aabbccddeeff"),
        );
        assert_eq!(
            request_attempt_from_headers(&headers).unwrap().to_string(),
            "00112233445566778899aabbccddeeff"
        );
        headers.insert(
            REQUEST_ATTEMPT_HEADER,
            HeaderValue::from_static("00112233445566778899AABBCCDDEEFF"),
        );
        assert!(request_attempt_from_headers(&headers).is_err());
    }

    #[test]
    fn server_timing_uses_the_four_stable_phase_names() {
        let receipt = openasr_core::NativeExecutionReceiptCollector::new();
        for (phase, micros) in [
            (openasr_core::RequestExecutionPhase::UploadIngest, 1_000),
            (openasr_core::RequestExecutionPhase::DecodeNormalize, 2_000),
            (openasr_core::RequestExecutionPhase::AdmissionWait, 3_000),
            (openasr_core::RequestExecutionPhase::Compute, 4_000),
        ] {
            receipt.record_phase_duration(phase, Duration::from_micros(micros));
        }
        let value = request_server_timing_header(&receipt.snapshot())
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(
            value,
            "upload_ingest;dur=1.000, decode_normalize;dur=2.000, admission_wait;dur=3.000, compute;dur=4.000"
        );
        assert!(!value.contains("audio_prep"));
        assert!(!value.contains("prepared_sample_attach"));
    }
}

// ── Axum HTTP handlers ────────────────────────────────────────────────────────

pub(crate) async fn transcriptions(
    State(runtime): State<ServerRuntime>,
    Query(query): Query<TranscriptionQuery>,
    headers: HeaderMap,
    Extension(auth): Extension<ServerAuth>,
    Extension(distribution): Extension<DistributionContext>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, ApiError> {
    if query.stream.unwrap_or(false) {
        let remote_compute_client = auth
            .read_pairing(&headers, ServerAuth::authorizes_remote_compute_client)
            .await?;
        return crate::realtime::stream_transcription(
            runtime,
            distribution,
            headers,
            auth,
            multipart,
            remote_compute_client,
            None,
        )
        .await;
    }

    run_offline_transcription_with_attempt(runtime, headers, auth, distribution, multipart, None)
        .await
}

/// `POST /v1/audio/precise-timeline`: produce a precise word/segment timeline
/// without re-running ASR.
///
/// Multipart fields:
/// - `file` (required): source audio for forced alignment
/// - exactly one of:
///   - `transcript`: plain-text manuscript (punctuation/case preserved in the
///     returned `text`; the aligner tokenizes by stripping punctuation except
///     letters, numbers, and apostrophes, splitting on ASCII whitespace, and
///     treating each CJK ideograph as its own token)
///   - `transcript_json`: verbose/json-style body with `text` + timed
///     `segments` (and optional `subtitle_cues` / `timeline_quality` /
///     `language`) used to refine an existing transcript
/// - `word_timestamps` (optional, default true): keep per-word arrays on the
///   dual-view result
/// - `language` (optional): ISO 639-1 or full name (`en` / `English`). Omitted
///   or `auto` defaults to `en`. Japanese and Korean fail closed.
/// - `execution_target` (optional): `auto` / `cpu` / `accelerated` / a physical GPU id from `GET /v1/devices`
/// - `response_format` (optional): `json`, `verbose_json` (default), `text`,
///   `srt`, `vtt`, `markdown` — SRT/VTT reuse the shared subtitle exporter
///
/// Returns the aligned [`Transcription`]. History persistence is left to the
/// caller (`POST /v1/history/{id}/transcript` with If-Match). Missing Forced
/// Aligner pack, unsupported language, empty normalized text, a degenerate
/// alignment, or an acoustically unconfident manuscript (mean chosen-bin
/// log-softmax below the calibrated threshold) fail closed. This is a compute
/// route: paired device tokens may call it; it is not operator-only.
pub(crate) async fn precise_timeline(
    State(runtime): State<ServerRuntime>,
    Query(query): Query<TranscriptionQuery>,
    headers: HeaderMap,
    Extension(auth): Extension<ServerAuth>,
    Extension(distribution): Extension<DistributionContext>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, ApiError> {
    if query.stream.unwrap_or(false) {
        return Err(ApiError::BadRequest(
            "The '?stream=true' query parameter is not supported on /v1/audio/precise-timeline. Forced alignment returns a complete timeline; retry without stream.".to_string(),
        ));
    }
    let parsed = parse_precise_timeline_multipart(multipart).await?;
    let remote_compute_client = auth
        .read_pairing(&headers, ServerAuth::authorizes_remote_compute_client)
        .await?;
    reject_device_token_return_speaker_embeddings(
        parsed.return_speaker_embeddings,
        remote_compute_client,
    )?;
    let PreciseTimelineUpload {
        transcription_id,
        audio_path,
        audio_temp,
        transcript,
        language_hint,
        keep_word_timestamps,
        execution_target,
        response_format,
        ..
    } = parsed;
    let execution_services = Arc::clone(&distribution.native_execution_services);
    let backend = runtime.backend;
    let ffmpeg_bin = runtime.ffmpeg_bin.clone();
    let ffmpeg_bin_explicit = runtime.ffmpeg_bin_explicit;
    let worker_runtime = runtime.clone();
    let worker_distribution = distribution.clone();
    let job = FileTranscriptionJob::new(
        runtime,
        distribution,
        audio_temp,
        transcription_id,
        None,
        None,
    );
    let audio_keepalive = Arc::clone(&job.upload);
    let (refined, _) = job
        .run(&auth, &headers, move |execution_context| {
            let runtime = worker_runtime;
            let distribution = worker_distribution;
            async move {
                // Acquire before spawning: disconnect may drop the HTTP future
                // before the blocking worker starts. The worker must retain
                // visible native occupancy.
                let admission = runtime.acquire_native_auxiliary_execution(
                    "precise-timeline",
                    execution_context.request_id.as_deref(),
                )?;
                tokio::task::spawn_blocking(move || {
                    let _completion = AuxiliaryExecutionCompletion {
                        admission: Some(admission),
                        runtime,
                        distribution,
                    };
                    if execution_context.is_canceled() {
                        return Err(ApiError::Backend(
                            openasr_core::BackendError::TranscriptionCanceled,
                        ));
                    }
                    let prepared = prepare_audio_input(
                        &audio_path,
                        &AudioPreparationOptions::new(backend)
                            .with_ffmpeg_bin(ffmpeg_bin)
                            .with_ffmpeg_bin_explicit(ffmpeg_bin_explicit)
                            .with_native_non_wav_conversion(true),
                    )
                    .map_err(ApiError::AudioPreparation)?;
                    let samples = if let Some(shared) = prepared.shared_samples() {
                        shared
                    } else {
                        Arc::new(
                            load_native_wav_16khz_mono_f32_v0(
                                prepared.path(),
                                "precise-timeline",
                                "precise-timeline audio",
                            )
                            .map_err(|error| {
                                ApiError::BadRequest(format!(
                                    "Could not load prepared audio for precise timeline: {error}"
                                ))
                            })?,
                        )
                    };
                    if samples.is_empty() {
                        return Err(ApiError::BadRequest(
                            "Uploaded audio decoded to zero samples; cannot refine timeline".into(),
                        ));
                    }
                    let _audio_keepalive = audio_keepalive;
                    let target = if openasr_core::backend_distribution::supervised_cpu_only() {
                        ExecutionTarget::Cpu
                    } else {
                        execution_target.unwrap_or_default()
                    };
                    let result = match transcript {
                        PreciseTimelineTranscript::Timed(transcription) => {
                            refine_existing_transcription_timeline(
                                *transcription,
                                samples.as_slice(),
                                execution_services.as_ref(),
                                target,
                                language_hint.as_deref(),
                                keep_word_timestamps,
                                &execution_context,
                            )
                            .map_err(ApiError::Backend)
                        }
                        PreciseTimelineTranscript::Plain(text) => align_plain_transcript_to_audio(
                            text,
                            samples.as_slice(),
                            execution_services.as_ref(),
                            target,
                            language_hint.as_deref(),
                            keep_word_timestamps,
                            &execution_context,
                        )
                        .map_err(ApiError::Backend),
                    };
                    if execution_context.is_canceled() {
                        return Err(ApiError::Backend(
                            openasr_core::BackendError::TranscriptionCanceled,
                        ));
                    }
                    result
                })
                .await
                .map_err(ApiError::BackendJoin)?
            }
        })
        .await;
    let refined = refined?;
    let rendered = render_transcription(&refined, response_format).map_err(ApiError::Serialize)?;
    let content_type = match response_format {
        ResponseFormat::Json | ResponseFormat::VerboseJson => mime::APPLICATION_JSON.as_ref(),
        ResponseFormat::Text
        | ResponseFormat::Srt
        | ResponseFormat::Vtt
        | ResponseFormat::Markdown => mime::TEXT_PLAIN_UTF_8.as_ref(),
    };
    let mut response_headers = HeaderMap::new();
    response_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    Ok((response_headers, rendered).into_response())
}

/// The worker owns native occupancy, including after an HTTP disconnect.
/// Release it before draining model switches, even for unregistered requests
/// (no transcription_id), early errors, or a panicking blocking worker.
pub(crate) struct AuxiliaryExecutionCompletion {
    pub(crate) admission: Option<AdmittedNativeExecution>,
    pub(crate) runtime: ServerRuntime,
    pub(crate) distribution: DistributionContext,
}

impl Drop for AuxiliaryExecutionCompletion {
    fn drop(&mut self) {
        drop(self.admission.take());
        apply_or_schedule_idle_switch_blocking(self.runtime.clone(), self.distribution.clone());
    }
}

#[derive(Debug)]
struct PreciseTimelineUpload {
    transcription_id: Option<String>,
    audio_path: PathBuf,
    /// Keeps the uploaded temp file alive until prepare/load finish.
    audio_temp: tempfile::TempPath,
    transcript: PreciseTimelineTranscript,
    language_hint: Option<String>,
    keep_word_timestamps: bool,
    execution_target: Option<ExecutionTarget>,
    response_format: ResponseFormat,
    return_speaker_embeddings: bool,
}

#[derive(Debug)]
enum PreciseTimelineTranscript {
    /// Boxed: `Transcription` carries optional speaker-embedding payloads and
    /// segment vectors; leaving it inline trips `large_enum_variant` against
    /// the plain-text arm.
    Timed(Box<Transcription>),
    Plain(String),
}

#[derive(Debug, serde::Deserialize)]
struct PreciseTimelineTranscriptBody {
    text: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    segments: Vec<openasr_core::Segment>,
    #[serde(default)]
    subtitle_cues: Vec<openasr_core::Segment>,
    #[serde(default)]
    timeline_quality: Option<openasr_core::TimelineQuality>,
}

impl PreciseTimelineTranscriptBody {
    fn into_transcription(self) -> Transcription {
        Transcription {
            text: self.text,
            language: self.language,
            segments: self.segments,
            subtitle_cues: self.subtitle_cues,
            timeline_quality: self.timeline_quality,
            ..Default::default()
        }
    }
}

async fn parse_precise_timeline_multipart(
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<PreciseTimelineUpload, ApiError> {
    let mut multipart = multipart.map_err(ApiError::MultipartRejection)?;
    let mut audio_temp: Option<tempfile::TempPath> = None;
    let mut transcript_json: Option<String> = None;
    let mut transcript_plain: Option<String> = None;
    let mut keep_word_timestamps = true;
    let mut common = CommonMultipartFields::default();

    while let Some(field) = multipart.next_field().await.map_err(ApiError::Multipart)? {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            audio_temp = Some(receive_uploaded_file(field).await?.temp);
            continue;
        }
        if CommonMultipartFields::is_common_field(&name) {
            let value = field.text().await.map_err(ApiError::Multipart)?;
            common.ingest(&name, &value)?;
            continue;
        }
        match name.as_str() {
            "transcript_json" => {
                transcript_json = Some(field.text().await.map_err(ApiError::Multipart)?);
            }
            "transcript" => {
                transcript_plain = Some(field.text().await.map_err(ApiError::Multipart)?);
            }
            "word_timestamps" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                keep_word_timestamps = parse_bool_field("word_timestamps", &value)?;
            }
            _ => {
                // Ignore unknown fields for forward compatibility.
                let _ = field.bytes().await.map_err(ApiError::Multipart)?;
            }
        }
    }

    let CommonMultipartFields {
        transcription_id,
        language,
        execution_target,
        response_format,
        return_speaker_embeddings,
    } = common;
    let response_format = response_format.unwrap_or(ResponseFormat::VerboseJson);
    let (audio_temp, transcript) = finalize_precise_timeline_fields(
        audio_temp,
        transcript_json.as_deref(),
        transcript_plain.as_deref(),
        language.clone(),
    )?;
    let audio_path = audio_temp.to_path_buf();

    Ok(PreciseTimelineUpload {
        transcription_id,
        audio_path,
        audio_temp,
        transcript,
        language_hint: language,
        keep_word_timestamps,
        execution_target,
        response_format,
        return_speaker_embeddings,
    })
}

/// Validate required precise-timeline multipart fields after streaming them.
/// Split out so missing-file / empty-segments paths are unit-testable without
/// standing up a full axum Multipart request.
fn finalize_precise_timeline_fields(
    audio_temp: Option<tempfile::TempPath>,
    transcript_json: Option<&str>,
    transcript_plain: Option<&str>,
    language_hint: Option<String>,
) -> Result<(tempfile::TempPath, PreciseTimelineTranscript), ApiError> {
    let audio_temp = audio_temp.ok_or_else(|| {
        ApiError::BadRequest(
            "Missing required form field: file (source audio for precise timeline)".into(),
        )
    })?;
    match (transcript_json, transcript_plain) {
        (Some(_), Some(_)) => Err(ApiError::BadRequest(
            "Provide exactly one of transcript (plain text) or transcript_json (timed transcript body)".into(),
        )),
        (None, None) => Err(ApiError::BadRequest(
            "Missing required form field: transcript (plain text) or transcript_json (timed transcript body)".into(),
        )),
        (None, Some(plain)) => {
            if plain.trim().is_empty() {
                return Err(ApiError::BadRequest(
                    "transcript must contain at least one non-whitespace character".into(),
                ));
            }
            Ok((audio_temp, PreciseTimelineTranscript::Plain(plain.to_string())))
        }
        (Some(transcript_raw), None) => {
            let body: PreciseTimelineTranscriptBody = serde_json::from_str(transcript_raw)
                .map_err(|error| ApiError::BadRequest(format!("Invalid transcript_json: {error}")))?;
            if body.segments.is_empty() {
                return Err(ApiError::BadRequest(
                    "transcript_json.segments must contain at least one timed segment".into(),
                ));
            }
            let mut transcription = body.into_transcription();
            if transcription.language.is_none() {
                transcription.language = language_hint;
            }
            Ok((
                audio_temp,
                PreciseTimelineTranscript::Timed(Box::new(transcription)),
            ))
        }
    }
}

#[cfg(test)]
mod precise_timeline_parse_tests {
    use super::{ApiError, PreciseTimelineTranscript, finalize_precise_timeline_fields};

    fn sample_transcript_json() -> String {
        serde_json::json!({
            "text": "hello",
            "segments": [{
                "start": 0.0,
                "end": 1.0,
                "text": "hello",
                "words": []
            }]
        })
        .to_string()
    }

    #[test]
    fn missing_file_is_bad_request() {
        let err =
            finalize_precise_timeline_fields(None, Some(&sample_transcript_json()), None, None)
                .expect_err("file is required");
        assert!(matches!(err, ApiError::BadRequest(message) if message.contains("file")));
    }

    #[test]
    fn missing_transcript_is_bad_request() {
        let audio = super::write_upload_temp_file(b"RIFF", ".wav").expect("temp");
        let err = finalize_precise_timeline_fields(Some(audio), None, None, None)
            .expect_err("transcript is required");
        assert!(matches!(err, ApiError::BadRequest(message) if message.contains("transcript")));
    }

    #[test]
    fn both_transcript_forms_are_bad_request() {
        let audio = super::write_upload_temp_file(b"RIFF", ".wav").expect("temp");
        let err = finalize_precise_timeline_fields(
            Some(audio),
            Some(&sample_transcript_json()),
            Some("hello"),
            None,
        )
        .expect_err("exactly one transcript form");
        assert!(matches!(err, ApiError::BadRequest(message) if message.contains("exactly one")));
    }

    #[test]
    fn empty_plain_transcript_is_bad_request() {
        let audio = super::write_upload_temp_file(b"RIFF", ".wav").expect("temp");
        let err = finalize_precise_timeline_fields(Some(audio), None, Some("  \n"), None)
            .expect_err("empty plain transcript must fail closed");
        assert!(matches!(err, ApiError::BadRequest(message) if message.contains("transcript")));
    }

    #[test]
    fn empty_segments_is_bad_request() {
        let audio = super::write_upload_temp_file(b"RIFF", ".wav").expect("temp");
        let body = r#"{"text":"","segments":[]}"#;
        let err = finalize_precise_timeline_fields(Some(audio), Some(body), None, None)
            .expect_err("empty segments must fail closed");
        assert!(matches!(err, ApiError::BadRequest(message) if message.contains("segments")));
    }

    #[test]
    fn valid_json_fields_parse() {
        let audio = super::write_upload_temp_file(b"RIFF", ".wav").expect("temp");
        let (temp, transcript) = finalize_precise_timeline_fields(
            Some(audio),
            Some(&sample_transcript_json()),
            None,
            None,
        )
        .expect("valid multipart fields");
        let PreciseTimelineTranscript::Timed(body) = transcript else {
            panic!("expected timed transcript");
        };
        assert_eq!(body.text, "hello");
        assert_eq!(body.segments.len(), 1);
        assert!(temp.to_path_buf().exists() || !temp.to_path_buf().as_os_str().is_empty());
    }

    #[test]
    fn valid_plain_transcript_parses() {
        let audio = super::write_upload_temp_file(b"RIFF", ".wav").expect("temp");
        let (_temp, transcript) =
            finalize_precise_timeline_fields(Some(audio), None, Some("hello world"), None)
                .expect("plain transcript");
        let PreciseTimelineTranscript::Plain(text) = transcript else {
            panic!("expected plain transcript");
        };
        assert_eq!(text, "hello world");
    }
}

/// OpenAI-compatible `/v1/audio/translations`: always X->English translation.
/// Clients of this route send no `task` field (the route implies translate), so
/// it injects `task=translate` and shares the transcription handler. Non-stream
/// only, matching the OpenAI translations contract.
pub(crate) async fn translations(
    State(runtime): State<ServerRuntime>,
    Query(query): Query<TranscriptionQuery>,
    headers: HeaderMap,
    Extension(auth): Extension<ServerAuth>,
    Extension(distribution): Extension<DistributionContext>,
    multipart: Result<Multipart, MultipartRejection>,
) -> Result<Response, ApiError> {
    if query.stream.unwrap_or(false) {
        let remote_compute_client = auth
            .read_pairing(&headers, ServerAuth::authorizes_remote_compute_client)
            .await?;
        return crate::realtime::stream_transcription(
            runtime,
            distribution,
            headers,
            auth,
            multipart,
            remote_compute_client,
            Some(TranscriptionTask::Translate),
        )
        .await;
    }
    run_offline_transcription_with_attempt(
        runtime,
        headers,
        auth,
        distribution,
        multipart,
        Some(TranscriptionTask::Translate),
    )
    .await
}

/// Mint or accept the request identity before entering the fallible upload and
/// native pipeline, then echo it on every terminal response. Invalid identity
/// syntax is the sole exception because no trustworthy value exists to echo.
async fn run_offline_transcription_with_attempt(
    runtime: ServerRuntime,
    headers: HeaderMap,
    auth: ServerAuth,
    distribution: DistributionContext,
    multipart: Result<Multipart, MultipartRejection>,
    task_override: Option<TranscriptionTask>,
) -> Result<Response, ApiError> {
    let request_attempt_id = request_attempt_from_headers(&headers)?;
    let mut response = match run_offline_transcription(
        runtime,
        headers,
        auth,
        distribution,
        multipart,
        task_override,
        request_attempt_id,
    )
    .await
    {
        Ok(response) => response,
        Err(error) => error.into_response(),
    };
    attach_request_attempt_header(&mut response, request_attempt_id);
    Ok(response)
}

/// Fixed denominator for the backward-compatible `done`/`total` ratio: `done /
/// total == fraction`. Only exists so clients that predate the `fraction` field
/// keep working; new clients read `fraction` directly.
const PROGRESS_LEGACY_SCALE: u32 = 1000;

#[derive(serde::Serialize)]
pub(crate) struct TranscriptionProgressBody {
    /// Coarse phase label of the in-flight run (`"decode"`, `"assemble"`, or
    /// `"align"`), or `null` when no native run is in flight. The UI may show this
    /// as phase text (e.g. "Refining word timestamps") next to the bar.
    phase: Option<&'static str>,
    /// Monotonic overall progress in `0.0..=1.0`; `0.0` when idle. Equals
    /// `overall_fraction` when stage-weighted progress is published.
    fraction: f32,
    /// Backward-compatible ratio for clients that predate `fraction`: `done/total`
    /// equals `fraction`. `total` is `0` when idle, so legacy clients still fall
    /// back to a time-based estimate exactly as before.
    done: u32,
    total: u32,
    /// Current pipeline stage (`prepare`, `load_model`, `diarize`,
    /// `identify_speakers`, `decode`, `punctuate`, `align`, `project`,
    /// `persist`), or null when idle.
    #[serde(skip_serializing_if = "Option::is_none")]
    stage: Option<&'static str>,
    /// Real completion of the current stage in `0.0..=1.0`, or null when
    /// indeterminate (no honest sub-progress yet).
    #[serde(skip_serializing_if = "Option::is_none")]
    stage_fraction: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    completed_units: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_units: Option<u64>,
    /// Cost-weighted overall completion (`= fraction` when present).
    #[serde(skip_serializing_if = "Option::is_none")]
    overall_fraction: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    indeterminate: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
}

impl TranscriptionProgressBody {
    /// `{phase:null,fraction:0,done:0,total:0}`: nothing running (or, for the
    /// id-scoped endpoint, this id has not published its first report yet --
    /// e.g. still resolving the model). Clients treat this canonical shape as
    /// "no signal yet" and keep their preparing state until a real stage is
    /// published.
    fn idle() -> Self {
        Self {
            phase: None,
            fraction: 0.0,
            done: 0,
            total: 0,
            stage: None,
            stage_fraction: None,
            completed_units: None,
            total_units: None,
            overall_fraction: None,
            indeterminate: None,
            detail: None,
        }
    }

    fn from_progress(progress: openasr_core::api::backend::NativeTranscriptionProgress) -> Self {
        let fraction = progress.overall_fraction.clamp(0.0, 1.0);
        Self {
            phase: Some(progress.phase.label()),
            fraction,
            done: (fraction * PROGRESS_LEGACY_SCALE as f32).round() as u32,
            total: PROGRESS_LEGACY_SCALE,
            stage: Some(progress.stage.label()),
            stage_fraction: progress.stage_fraction,
            completed_units: progress.completed_units,
            total_units: progress.total_units,
            overall_fraction: Some(fraction),
            indeterminate: Some(progress.indeterminate),
            detail: progress.detail,
        }
    }
}

/// `GET /v1/audio/transcriptions/{id}/progress`: progress of the file
/// transcription registered under `id`, for the UI progress bar. Returns the
/// canonical idle body when `id` has not published a report yet (still
/// resolving the model) or has already finished/never
/// existed -- there is no ambiguity to fail closed on here, since `id` always
/// names exactly one run. A live duplicate id is rejected at registration.
pub(crate) async fn transcription_progress_by_id(
    AxumPath(id): AxumPath<String>,
    Extension(auth): Extension<crate::ServerAuth>,
    Extension(distribution): Extension<DistributionContext>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let owner = distribution.transcription_owner(&id);
    let caller = auth
        .read_pairing(&headers, ServerAuth::pairing_device_id_for_headers)
        .await?;
    if !caller_may_control_transcription(
        owner.as_deref(),
        caller.as_deref(),
        auth.authorizes_pairing_admin(&headers),
    ) {
        return Ok(Json(TranscriptionProgressBody::idle()).into_response());
    }
    let body = match openasr_core::api::backend::native_transcription_progress_for_id(&id) {
        Some(progress) => TranscriptionProgressBody::from_progress(progress),
        None => TranscriptionProgressBody::idle(),
    };
    Ok(Json(body).into_response())
}

/// Wire status returned by the pause/resume/cancel control endpoints.
#[derive(serde::Serialize)]
pub(crate) struct TranscriptionControlBody {
    /// The client-supplied transcription id the control acted on.
    id: String,
    /// The requested control state: `"paused"`, `"running"` (after resume), or
    /// `"canceled"`. This is the request that was recorded on the in-flight run;
    /// the actual decode observes it at the next long-form slice boundary.
    state: &'static str,
}

/// RAII cleanup that removes an in-flight transcription's control from the
/// registry when the request handler returns (success, error, or cancel), so a
/// finished transcription's id can never be paused/canceled afterward.
///
/// This is also the leak-prevention safety net for a client that disconnects
/// mid-run. A paused (or still-decoding) native transcription holds its
/// `spawn_blocking` worker thread parked on `TranscriptionControl`'s Condvar
/// until a resume/cancel arrives; if the client goes away first (closes the
/// connection, or the app quits), nothing would ever wake that thread. Axum
/// drops the handler's async future when the connection closes, which drops
/// every local still live at the suspended `.await` point -- including this
/// guard. While `armed`, `Drop` fires `control.request_cancel()` so the
/// worker wakes at the next slice boundary (immediately, if it was parked
/// mid-pause) and unwinds through `TranscriptionCanceled` instead of leaking
/// its thread forever. `disarm()` is called right after the decode call
/// returns on its own (success or failure) -- from that point on there is no
/// more worker thread to protect, so a normal completion must never also
/// fire a spurious cancel.
struct ActiveTranscriptionCleanup {
    runtime: Option<ServerRuntime>,
    distribution: DistributionContext,
    policy: RemoteRuntimePolicy,
    transcription_id: String,
    control: Arc<openasr_core::TranscriptionControl>,
    armed: bool,
}

impl ActiveTranscriptionCleanup {
    fn new(
        runtime: Option<ServerRuntime>,
        distribution: DistributionContext,
        policy: RemoteRuntimePolicy,
        transcription_id: String,
        control: Arc<openasr_core::TranscriptionControl>,
    ) -> Self {
        Self {
            runtime,
            distribution,
            policy,
            transcription_id,
            control,
            armed: true,
        }
    }

    fn observe_idle(&self) {
        if let Some(runtime) = self.runtime.clone() {
            schedule_apply_pending_idle_switch_when_native_idle(runtime, self.distribution.clone());
        }
    }

    /// Disarms the disconnect-cancel safety net. Call this once the decode
    /// call has returned by itself (success or failure); doing so before then
    /// would let a genuine mid-decode disconnect leak the worker thread.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ActiveTranscriptionCleanup {
    fn drop(&mut self) {
        if self.armed {
            self.control.request_cancel();
            if self.policy.is_file_queued(&self.transcription_id) {
                self.policy.cancel_file(&self.transcription_id);
                self.observe_idle();
            } else if self.policy.file_running().as_deref() == Some(self.transcription_id.as_str())
            {
                // Abort must release the FIFO immediately. Native occupancy is
                // still visible via has_active_sessions, so a follow-up file
                // waits there instead of jumping a still-running worker.
                self.policy.finish_file(&self.transcription_id);
                self.observe_idle();
            } else {
                self.observe_idle();
            }
        } else {
            self.policy.finish_file(&self.transcription_id);
            self.observe_idle();
        }
        self.distribution
            .clear_transcription_if_current(&self.transcription_id, &self.control);
    }
}

fn control_body_response(id: String, state: &'static str) -> Result<Response, ApiError> {
    Ok((
        StatusCode::ACCEPTED,
        Json(TranscriptionControlBody { id, state }),
    )
        .into_response())
}

fn active_transcription_control(
    distribution: &DistributionContext,
    id: &str,
) -> Result<Arc<openasr_core::TranscriptionControl>, ApiError> {
    distribution.transcription_control(id).ok_or_else(|| {
        ApiError::NotFound(format!(
            "No in-flight transcription with id '{id}'. It may have already finished, been canceled, or never opted into control (missing transcription_id)."
        ))
    })
}

pub(crate) fn file_slot_occupied(runtime: &ServerRuntime, except_id: Option<&str>) -> bool {
    let policy = runtime.native_execution.remote_policy();
    let other_file = policy
        .file_running()
        .is_some_and(|running| except_id != Some(running.as_str()));
    other_file || runtime.native_execution.has_active_sessions() || policy.has_held_realtime()
}

async fn wait_for_file_admission(
    runtime: &ServerRuntime,
    id: &str,
    control: &openasr_core::TranscriptionControl,
) -> Result<(), ApiError> {
    let policy = runtime.native_execution.remote_policy();
    loop {
        if control.is_canceled() {
            policy.cancel_file(id);
            return Err(ApiError::Backend(
                openasr_core::BackendError::TranscriptionCanceled,
            ));
        }
        let occupied = file_slot_occupied(runtime, Some(id));
        match policy.admit_file(id, occupied) {
            Err(RemoteAdmitError::PendingIdleSwitch) => {
                return Err(ApiError::Conflict(PENDING_IDLE_SWITCH_MESSAGE.to_string()));
            }
            Ok(FileAdmit::Running) => return Ok(()),
            Ok(FileAdmit::Queued) => {
                tokio::select! {
                    _ = policy.notified() => {}
                    _ = tokio::time::sleep(Duration::from_millis(50)) => {}
                }
            }
        }
    }
}

async fn record_file_operator_run(
    runtime: &ServerRuntime,
    distribution: &DistributionContext,
    auth: &ServerAuth,
    headers: &HeaderMap,
    started: Instant,
    error_type: Option<&str>,
) {
    let device_name = match auth
        .read_pairing(headers, ServerAuth::pairing_device_id_for_headers)
        .await
    {
        Ok(device_id) => device_id.unwrap_or_else(|| "operator".to_string()),
        Err(error) => {
            eprintln!("openasr-server: could not record file run: {error}");
            schedule_apply_pending_idle_switch_when_native_idle(
                runtime.clone(),
                distribution.clone(),
            );
            return;
        }
    };
    let started_at = SystemTime::now()
        .checked_sub(started.elapsed())
        .unwrap_or_else(SystemTime::now);
    runtime
        .native_execution
        .remote_policy()
        .record_run(OperatorRunRecord {
            device_name,
            started_at,
            duration: started.elapsed(),
            kind: "file".to_string(),
            success: error_type.is_none(),
            error_type: error_type.map(str::to_string),
        });
    schedule_apply_pending_idle_switch_when_native_idle(runtime.clone(), distribution.clone());
}

fn register_active_transcription(
    distribution: &DistributionContext,
    id: &str,
    owner_device_id: Option<&str>,
) -> Result<Arc<openasr_core::TranscriptionControl>, ApiError> {
    let control = Arc::new(openasr_core::TranscriptionControl::new());
    if distribution.try_register_transcription(id, Arc::clone(&control)) {
        distribution.set_transcription_owner(id, owner_device_id);
        Ok(control)
    } else {
        Err(ApiError::Conflict(format!(
            "A native transcription with id '{id}' is already in flight. Use a unique transcription_id for each concurrent request."
        )))
    }
}

pub(crate) fn caller_may_control_transcription(
    owner_device_id: Option<&str>,
    caller_device_id: Option<&str>,
    caller_is_operator: bool,
) -> bool {
    if caller_is_operator {
        return true;
    }
    match (owner_device_id, caller_device_id) {
        (Some(owner), Some(caller)) => owner == caller,
        // Missing owner is an operator-local job. A caller with no device id
        // is the local operator path (pairing disabled). A paired device
        // cannot control it.
        (None, None) => true,
        (None, Some(_)) | (Some(_), None) => false,
    }
}

async fn require_transcription_control(
    distribution: &DistributionContext,
    auth: &crate::ServerAuth,
    headers: &HeaderMap,
    id: &str,
) -> Result<Arc<openasr_core::TranscriptionControl>, ApiError> {
    let control = active_transcription_control(distribution, id)?;
    let owner = distribution.transcription_owner(id);
    let caller = auth
        .read_pairing(headers, ServerAuth::pairing_device_id_for_headers)
        .await?;
    if !caller_may_control_transcription(
        owner.as_deref(),
        caller.as_deref(),
        auth.authorizes_pairing_admin(headers),
    ) {
        return Err(ApiError::Forbidden(
            "Only the device that started this transcription can control it.".to_string(),
        ));
    }
    Ok(control)
}

/// `POST /v1/audio/transcriptions/{id}/cancel`: cancel an in-flight file
/// transcription. The decode stops at the next long-form slice boundary and the
/// original transcription request fails closed with a canceled status; the
/// already-decoded portion is discarded (see `BackendError::TranscriptionCanceled`).
pub(crate) async fn cancel_transcription_job(
    State(runtime): State<ServerRuntime>,
    AxumPath(id): AxumPath<String>,
    Extension(auth): Extension<crate::ServerAuth>,
    Extension(distribution): Extension<DistributionContext>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let control = require_transcription_control(&distribution, &auth, &headers, &id).await?;
    control.request_cancel();
    if runtime.native_execution.remote_policy().is_file_queued(&id) {
        runtime.native_execution.remote_policy().cancel_file(&id);
    }
    control_body_response(id, "canceled")
}

/// `POST /v1/audio/transcriptions/{id}/pause`: pause an in-flight file
/// transcription at the next long-form slice boundary. The decode thread (and
/// the original request) block until a matching resume or cancel arrives.
pub(crate) async fn pause_transcription_job(
    AxumPath(id): AxumPath<String>,
    Extension(auth): Extension<crate::ServerAuth>,
    Extension(distribution): Extension<DistributionContext>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    require_transcription_control(&distribution, &auth, &headers, &id)
        .await?
        .request_pause();
    control_body_response(id, "paused")
}

/// `POST /v1/audio/transcriptions/{id}/resume`: resume a paused in-flight file
/// transcription. Decoding continues from the next slice within the same
/// in-flight run, keeping the already-accumulated segments.
pub(crate) async fn resume_transcription_job(
    AxumPath(id): AxumPath<String>,
    Extension(auth): Extension<crate::ServerAuth>,
    Extension(distribution): Extension<DistributionContext>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    require_transcription_control(&distribution, &auth, &headers, &id)
        .await?
        .request_resume();
    control_body_response(id, "running")
}

/// Owns one file job's upload temp file, control registration and removal,
/// FIFO/native admission, disconnect cancellation, and terminal receipt.
/// JSON, SSE, and precise timeline only supply their audio work and format
/// the returned transcription.
pub(crate) struct FileTranscriptionJob {
    runtime: ServerRuntime,
    distribution: DistributionContext,
    transcription_id: Option<String>,
    request_attempt_id: Option<openasr_core::RequestAttemptId>,
    request_receipt: Option<openasr_core::NativeExecutionReceiptCollector>,
    execution_context: Option<Arc<openasr_core::RequestExecutionContext>>,
    cleanup: Option<ActiveTranscriptionCleanup>,
    /// Stops an unregistered request when its client disconnects.
    cancel_on_drop: Option<Arc<openasr_core::TranscriptionControl>>,
    upload: Arc<tempfile::TempPath>,
}

impl Drop for FileTranscriptionJob {
    fn drop(&mut self) {
        if let Some(control) = self.cancel_on_drop.take() {
            control.request_cancel();
        }
    }
}

impl FileTranscriptionJob {
    fn new(
        runtime: ServerRuntime,
        distribution: DistributionContext,
        upload: tempfile::TempPath,
        transcription_id: Option<String>,
        request_attempt_id: Option<openasr_core::RequestAttemptId>,
        request_receipt: Option<openasr_core::NativeExecutionReceiptCollector>,
    ) -> Self {
        Self {
            runtime,
            distribution,
            transcription_id,
            request_attempt_id,
            request_receipt,
            execution_context: None,
            cleanup: None,
            cancel_on_drop: None,
            upload: Arc::new(upload),
        }
    }

    fn configure_execution_context(
        &self,
        mut execution_context: openasr_core::RequestExecutionContext,
    ) -> Arc<openasr_core::RequestExecutionContext> {
        if let Some(request_attempt_id) = self.request_attempt_id {
            execution_context = execution_context.with_request_attempt_id(request_attempt_id);
        }
        if let Some(receipt) = self.request_receipt.as_ref() {
            execution_context = execution_context.with_native_execution_receipt(receipt.clone());
        }
        Arc::new(execution_context)
    }

    async fn admit(
        &mut self,
        auth: &ServerAuth,
        headers: &HeaderMap,
    ) -> Result<Arc<openasr_core::RequestExecutionContext>, ApiError> {
        let Some(id) = self.transcription_id.clone() else {
            if !self
                .runtime
                .native_execution
                .remote_policy()
                .admits_new_tasks()
            {
                return Err(ApiError::Conflict(PENDING_IDLE_SWITCH_MESSAGE.to_string()));
            }
            if file_slot_occupied(&self.runtime, None) {
                return Err(ApiError::Busy(SERVER_BUSY_MESSAGE.to_string()));
            }
            let control = Arc::new(openasr_core::TranscriptionControl::new());
            self.cancel_on_drop = Some(Arc::clone(&control));
            let execution_context = self.configure_execution_context(
                openasr_core::RequestExecutionContext::new(None, control),
            );
            self.execution_context = Some(Arc::clone(&execution_context));
            return Ok(execution_context);
        };
        let owner = auth
            .read_pairing(headers, ServerAuth::pairing_device_id_for_headers)
            .await?;
        let control = register_active_transcription(&self.distribution, &id, owner.as_deref())?;
        let cleanup = ActiveTranscriptionCleanup::new(
            Some(self.runtime.clone()),
            self.distribution.clone(),
            self.runtime.native_execution.remote_policy().clone(),
            id.clone(),
            Arc::clone(&control),
        );
        wait_for_file_admission(&self.runtime, &id, &control).await?;
        let execution_context = self.configure_execution_context(
            openasr_core::RequestExecutionContext::new(Some(id), control),
        );
        self.execution_context = Some(Arc::clone(&execution_context));
        self.cleanup = Some(cleanup);
        Ok(execution_context)
    }

    fn finish(
        mut self,
        result: Result<Transcription, ApiError>,
    ) -> Result<Transcription, ApiError> {
        let canceled = self
            .execution_context
            .as_ref()
            .is_some_and(|execution_context| execution_context.is_canceled());
        self.cancel_on_drop = None;
        if let Some(cleanup) = self.cleanup.as_mut() {
            cleanup.disarm();
        }
        let terminal = if result.is_ok() {
            openasr_core::RequestExecutionTerminal::Succeeded
        } else if canceled {
            openasr_core::RequestExecutionTerminal::Canceled
        } else {
            openasr_core::RequestExecutionTerminal::Failed
        };
        if let Some(receipt) = self.request_receipt.as_ref() {
            receipt.record_terminal(terminal);
        }
        if canceled && result.is_err() {
            Err(ApiError::Backend(
                openasr_core::BackendError::TranscriptionCanceled,
            ))
        } else {
            result
        }
    }

    /// Runs one admitted unit of file work. The flag reports whether the job
    /// was admitted, which decides if a failure counts as an operator run.
    async fn run<F, Fut>(
        mut self,
        auth: &ServerAuth,
        headers: &HeaderMap,
        work: F,
    ) -> (Result<Transcription, ApiError>, bool)
    where
        F: FnOnce(Arc<openasr_core::RequestExecutionContext>) -> Fut,
        Fut: std::future::Future<Output = Result<Transcription, ApiError>>,
    {
        let execution_context = match self.admit(auth, headers).await {
            Ok(execution_context) => execution_context,
            Err(error) => return (Err(error), false),
        };
        let result = work(execution_context).await;
        (self.finish(result), true)
    }

    /// Transcribes the upload for the JSON and SSE routes and writes the
    /// operator run. Precise timeline is not an operator run and uses `run`.
    pub(crate) async fn transcribe(
        self,
        auth: &ServerAuth,
        headers: &HeaderMap,
        request: TranscriptionRequest,
    ) -> Result<Transcription, ApiError> {
        let runtime = self.runtime.clone();
        let distribution = self.distribution.clone();
        let started = Instant::now();
        let (result, admitted) = self
            .run(auth, headers, |execution_context| {
                transcribe_with_runtime_and_catalog(
                    runtime.clone(),
                    request,
                    execution_context,
                    Some(distribution.clone()),
                )
            })
            .await;
        let error_type = match &result {
            Ok(_) => None,
            Err(ApiError::Backend(openasr_core::BackendError::TranscriptionCanceled)) => {
                Some("canceled")
            }
            Err(_) if admitted => Some("error"),
            Err(_) => return result,
        };
        record_file_operator_run(&runtime, &distribution, auth, headers, started, error_type).await;
        result
    }
}

/// Shared non-streaming transcription/translation core. `task_override` forces
/// the task regardless of the request body (used by the translations alias) and
/// wins over both the multipart field and saved preferences.
async fn run_offline_transcription(
    runtime: ServerRuntime,
    headers: HeaderMap,
    auth: ServerAuth,
    distribution: DistributionContext,
    multipart: Result<Multipart, MultipartRejection>,
    task_override: Option<TranscriptionTask>,
    request_attempt_id: openasr_core::RequestAttemptId,
) -> Result<Response, ApiError> {
    let (home, catalog) = http_upload_catalog(distribution.clone(), runtime.backend).await?;
    let upload_ingest_started = Instant::now();
    let parsed = parse_transcription_multipart(multipart, runtime.backend, catalog.as_ref()).await;
    let upload_ingest_duration = upload_ingest_started.elapsed();
    openasr_core::stage_timing::log_stage(
        "http_transcription",
        "upload_ingest",
        upload_ingest_duration,
    );
    let mut parsed = parsed?;
    let request_receipt = (runtime.backend == BackendKind::Native)
        .then(openasr_core::NativeExecutionReceiptCollector::new);
    if let Some(receipt) = request_receipt.as_ref() {
        receipt.record_phase_duration(
            openasr_core::RequestExecutionPhase::UploadIngest,
            upload_ingest_duration,
        );
    }
    let remote_compute_client = auth
        .read_pairing(&headers, ServerAuth::authorizes_remote_compute_client)
        .await?;
    if remote_compute_client {
        apply_remote_compute_client_request_policy(&mut parsed.request);
    }
    reject_device_token_speaker_embeddings(&parsed.request, remote_compute_client)?;
    if parsed.stream_form_field {
        // Fail closed instead of silently returning a JSON body an OpenAI SDK
        // streaming client would hang on (it expects `transcript.text.*` SSE
        // events, which this server does not emit).
        return Err(ApiError::BadRequest(
            "The 'stream' form field is not supported. SSE streaming on this server is the OpenASR realtime protocol, enabled with the '?stream=true' query parameter, and does not emit OpenAI transcript.text.* events -- OpenAI SDK stream=True calls cannot parse it. Retry without 'stream' for a complete response, or POST to /v1/audio/transcriptions?stream=true and handle OpenASR realtime events.".to_string(),
        ));
    }
    let preferences =
        blocking_request(move || Ok::<_, ApiError>(load_transcription_preferences(&home))).await?;
    parsed.apply_transcription_preferences(remote_compute_client, preferences.as_ref())?;
    // The translations alias forces translate over the body/preferences.
    if let Some(task) = task_override {
        parsed.request.task = Some(task);
    }
    parsed.request.source = if task_override == Some(TranscriptionTask::Translate) {
        openasr_core::RequestSource::ServerTranslate
    } else {
        openasr_core::RequestSource::ServerTranscribe
    };
    let (job, request, response_format) = parsed.into_file_job(
        runtime.clone(),
        distribution.clone(),
        Some(request_attempt_id),
        request_receipt.clone(),
    );
    let history_request = request.clone();
    let transcription = job.transcribe(&auth, &headers, request).await?;
    let rendered =
        render_transcription(&transcription, response_format).map_err(ApiError::Serialize)?;
    let truncated = truncated_decodes_header_value(&transcription);
    let truncated_sources = truncated_source_ranges_header_value(&transcription);
    // History is a best-effort audit side-write: a successful transcription must
    // not fail because the history store could not be written (e.g. a read-only
    // or misconfigured OPENASR_HOME). Log and continue; the realtime path already
    // treats history the same way.
    let history_id = if !auth
        .read_pairing(&headers, ServerAuth::authorizes_remote_compute_client)
        .await?
    {
        match blocking_request(move || {
            record_file_transcription_history(
                &distribution,
                &history_request,
                &transcription,
                response_format,
            )
        })
        .await
        {
            Ok(entry) => entry.map(|entry| entry.id),
            Err(error) => {
                eprintln!(
                    "openasr-server: could not record file transcription history (continuing): {error}"
                );
                None
            }
        }
    } else {
        None
    };

    let content_type = match response_format {
        ResponseFormat::Json | ResponseFormat::VerboseJson => mime::APPLICATION_JSON.as_ref(),
        ResponseFormat::Text
        | ResponseFormat::Srt
        | ResponseFormat::Vtt
        | ResponseFormat::Markdown => mime::TEXT_PLAIN_UTF_8.as_ref(),
    };

    let mut response_headers = HeaderMap::new();
    response_headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    if let Some(receipt) = request_receipt.as_ref()
        && let Some(value) = request_server_timing_header(&receipt.snapshot())
    {
        response_headers.insert("server-timing", value);
    }
    if let Some(history_id) = history_id {
        response_headers.insert(
            "x-openasr-history-id",
            HeaderValue::from_str(&history_id)
                .expect("generated history id is a valid HTTP header"),
        );
    }
    // `json` / `verbose_json` carry the truncation structurally; `text`, `srt`,
    // `vtt` and `markdown` have nowhere to put it, and a client cannot be asked
    // to guess. The header is set for every format so one check works
    // regardless of what the client asked for.
    if let Some(value) = truncated {
        response_headers.insert(
            "x-openasr-truncated",
            HeaderValue::from_str(&value)
                .expect("truncation summary is ASCII and valid as a header"),
        );
    }
    if let Some(value) = truncated_sources {
        response_headers.insert(
            "x-openasr-truncated-source-ranges",
            HeaderValue::from_str(&value)
                .expect("truncation source ranges are ASCII and valid as a header"),
        );
    }
    Ok((response_headers, rendered).into_response())
}

/// Cap on how many truncated-decode entries the `x-openasr-truncated` header
/// spells out. A ~6KB header per entry on a long, degraded transcript can
/// produce ~180 entries and blow past common reverse-proxy header-size
/// defaults (e.g. nginx's `proxy_buffer_size`); the full list is always
/// available in the JSON body, so the header only needs to say "here's a
/// sample, and how many more there are."
const TRUNCATED_HEADER_ENTRY_LIMIT: usize = 8;

/// Summarize a transcript's truncated decodes for the `x-openasr-truncated`
/// response header as `<slice>:<reason>[@<seconds>s]` entries joined by `;`,
/// where `<slice>` is the 1-based long-form slice index or `single-pass`.
/// `None` when the transcript covers its audio, so the header is absent on a
/// healthy response.
///
/// Bounded to [`TRUNCATED_HEADER_ENTRY_LIMIT`] entries; beyond that, a
/// trailing `+<n> more` entry replaces the rest so the header stays a fixed,
/// small size regardless of how many slices degraded. The full, unbounded
/// list is always in the JSON body.
fn truncated_decodes_header_value(transcription: &openasr_core::Transcription) -> Option<String> {
    if transcription.truncated_decodes.is_empty() {
        return None;
    }
    let total = transcription.truncated_decodes.len();
    let mut entries: Vec<String> = transcription
        .truncated_decodes
        .iter()
        .take(TRUNCATED_HEADER_ENTRY_LIMIT)
        .map(|truncated| {
            let slice = match truncated.slice_index {
                Some(index) => index.to_string(),
                None => "single-pass".to_string(),
            };
            let anchor = truncated
                .truncation
                .transcript_covers_up_to_seconds
                .map(|seconds| format!("@{seconds:.2}s"))
                .unwrap_or_default();
            format!("{slice}:{}{anchor}", truncated.truncation.reason.as_str())
        })
        .collect();
    let remaining = total.saturating_sub(TRUNCATED_HEADER_ENTRY_LIMIT);
    if remaining > 0 {
        entries.push(format!("+{remaining} more"));
    }
    Some(entries.join(";"))
}

/// Summarize the original-recording input windows for
/// `x-openasr-truncated-source-ranges` as `<slice>@<start>-<end>` entries
/// joined by `;`, with seconds implied and `<slice>` matching
/// `x-openasr-truncated`. The range is an input-window locator, not an exact
/// missing-audio interval. The same bounded-prefix and `+<n> more` rule as
/// [`truncated_decodes_header_value`] applies.
fn truncated_source_ranges_header_value(
    transcription: &openasr_core::Transcription,
) -> Option<String> {
    let ranges = transcription.truncated_source_audio_ranges();
    let mut known = transcription.truncated_decodes.iter().filter_map(|decode| {
        ranges
            .get(&decode.slice_index)
            .map(|range| (decode.slice_index, range))
    });
    let mut entries: Vec<String> = known
        .by_ref()
        .take(TRUNCATED_HEADER_ENTRY_LIMIT)
        .map(|(index, range)| {
            let slice = index.map_or_else(|| "single-pass".to_string(), |index| index.to_string());
            format!(
                "{slice}@{:.2}-{:.2}",
                range.start_seconds, range.end_seconds
            )
        })
        .collect();
    if entries.is_empty() {
        return None;
    }
    let remaining = known.count();
    if remaining > 0 {
        entries.push(format!("+{remaining} more"));
    }
    Some(entries.join(";"))
}

#[cfg(test)]
mod truncated_header_tests {
    use openasr_core::api::backend::TranscriptionLongFormMetadata;
    use openasr_core::{DecodeTruncation, DecodeTruncationReason, Transcription, TruncatedDecode};

    use super::{
        TRUNCATED_HEADER_ENTRY_LIMIT, truncated_decodes_header_value,
        truncated_source_ranges_header_value,
    };

    fn transcription_with_truncations(count: usize) -> Transcription {
        Transcription {
            text: String::new(),
            segments: Vec::new(),
            longform: Some(TranscriptionLongFormMetadata {
                chunk_count: count,
                skipped_silent_chunks: 0,
                duplicate_merge_count: 0,
                provenance: vec![format!(
                    "core.native.decode.truncated:slices={}",
                    (0..count)
                        .map(|index| format!(
                            "{}@{}.00s:budget-exhausted:input=[{}s,{}s)",
                            index + 1,
                            index,
                            index * 10,
                            (index + 1) * 10
                        ))
                        .collect::<Vec<_>>()
                        .join(";")
                )],
            }),
            language: None,
            truncated_decodes: (0..count)
                .map(|index| TruncatedDecode {
                    slice_index: Some(index + 1),
                    truncation: DecodeTruncation {
                        reason: DecodeTruncationReason::BudgetExhausted,
                        transcript_covers_up_to_seconds: Some(index as f32),
                    },
                })
                .collect(),
            unnamed_speakers: Vec::new(),
            ..Default::default()
        }
    }

    #[test]
    fn no_truncations_omits_the_header() {
        assert_eq!(
            truncated_decodes_header_value(&transcription_with_truncations(0)),
            None
        );
    }

    #[test]
    fn old_truncation_without_source_provenance_keeps_original_header() {
        let mut transcription = transcription_with_truncations(1);
        transcription.longform = None;
        assert_eq!(
            truncated_decodes_header_value(&transcription).as_deref(),
            Some("1:budget-exhausted@0.00s")
        );
        assert_eq!(truncated_source_ranges_header_value(&transcription), None);
    }

    #[test]
    fn a_handful_of_truncations_lists_every_one() {
        let transcription = transcription_with_truncations(3);
        let value = truncated_decodes_header_value(&transcription).unwrap();
        assert_eq!(value.split(';').count(), 3);
        assert!(!value.contains("more"));
        assert_eq!(
            truncated_source_ranges_header_value(&transcription),
            Some("1@0.00-10.00;2@10.00-20.00;3@20.00-30.00".to_string())
        );
    }

    /// A long, degraded transcript can produce on the order of 180 truncated
    /// slices (~6KB spelled out in full), which is well past a typical
    /// reverse-proxy header-size default. The header must stay bounded: a
    /// fixed prefix plus a machine-parseable "how many more" suffix, with the
    /// complete list left to the JSON body.
    #[test]
    fn many_truncations_bound_the_header_to_a_fixed_prefix() {
        let total = 181;
        let transcription = transcription_with_truncations(total);
        let value = truncated_decodes_header_value(&transcription).unwrap();
        let source_ranges = truncated_source_ranges_header_value(&transcription).unwrap();

        assert!(
            value.len() < 512,
            "header must stay bounded regardless of slice count, got {} bytes: {value}",
            value.len()
        );

        let entries: Vec<&str> = value.split(';').collect();
        assert_eq!(entries.len(), TRUNCATED_HEADER_ENTRY_LIMIT + 1);

        for entry in &entries[..TRUNCATED_HEADER_ENTRY_LIMIT] {
            assert!(!entry.contains("more"), "{entry}");
        }

        let overflow_marker = entries[TRUNCATED_HEADER_ENTRY_LIMIT];
        let expected_remaining = total - TRUNCATED_HEADER_ENTRY_LIMIT;
        assert_eq!(overflow_marker, format!("+{expected_remaining} more"));

        let source_range_entries: Vec<&str> = source_ranges.split(';').collect();
        assert_eq!(source_range_entries.len(), TRUNCATED_HEADER_ENTRY_LIMIT + 1);
        assert_eq!(
            source_range_entries[TRUNCATED_HEADER_ENTRY_LIMIT],
            format!("+{expected_remaining} more")
        );
    }
}

// ── History / auth helpers ────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) fn is_remote_compute_client_request(headers: &HeaderMap, auth: &ServerAuth) -> bool {
    // A paired device credential is the authority boundary. The transport
    // marker remains part of the client wire contract, but it cannot be a
    // security switch: a paired device that accidentally or deliberately
    // omits the header must still be isolated from local history and Voice ID.
    auth.authorizes_remote_compute_client(headers)
}

/// Remote clients never send enrolled Voice ID or local hardware policy.
/// Speaker separation becomes anonymous labels; threads/target come from the
/// operator machine preference (filled later) or Auto.
pub(crate) fn apply_remote_compute_client_request_policy(request: &mut TranscriptionRequest) {
    if request.voice_id {
        request.voice_id = false;
        request.anonymous_diarize = true;
    }
    request.voice_id_segmenter = Default::default();
    request.inference_threads = None;
    request.execution_target = None;
}

const SPEAKER_EMBEDDINGS_DEVICE_TOKEN_FORBIDDEN: &str = "Speaker embeddings are biometric-derived data and cannot be returned to a remote-compute device token. Omit return_speaker_embeddings to continue with anonymous speaker labels. Operator and loopback clients are not restricted.";

pub(crate) fn reject_device_token_speaker_embeddings(
    request: &TranscriptionRequest,
    remote_compute_client: bool,
) -> Result<(), ApiError> {
    reject_device_token_return_speaker_embeddings(
        request.return_speaker_embeddings,
        remote_compute_client,
    )
}

pub(crate) fn reject_device_token_return_speaker_embeddings(
    return_speaker_embeddings: bool,
    remote_compute_client: bool,
) -> Result<(), ApiError> {
    if return_speaker_embeddings && remote_compute_client {
        return Err(ApiError::Authorization(
            SPEAKER_EMBEDDINGS_DEVICE_TOKEN_FORBIDDEN.to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn reject_streaming_speaker_embeddings(
    request: &TranscriptionRequest,
) -> Result<(), ApiError> {
    if request.return_speaker_embeddings {
        return Err(ApiError::BadRequest(
            "Returning per-speaker vectors is not supported on streaming transcription."
                .to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn record_file_transcription_history(
    distribution: &DistributionContext,
    request: &TranscriptionRequest,
    transcription: &openasr_core::Transcription,
    output_format: ResponseFormat,
) -> Result<Option<openasr_core::realtime::history::DaemonHistoryEntry>, ApiError> {
    let home = distribution.openasr_home()?;
    // History persistence is governed solely by the saved-history scope
    // (`history_retention`). `auto_save` controls transcript-file exports and
    // must not gate history. "Off" retention is fail-fast: never write a
    // transcript we would only prune away on the next sweep.
    let document = load_config_document(&home).unwrap_or_default();
    if !document
        .preferences
        .history_retention
        .persists_new_entries()
    {
        return Ok(None);
    }
    let store = DaemonHistoryStore::open(&home);
    let entry = store
        .record(DaemonHistoryRecord {
            kind: DaemonHistoryKind::File,
            model: request.model_id.clone(),
            source_name: request.display_file_name.clone().or_else(|| {
                request
                    .input
                    .file_path()?
                    .file_name()?
                    .to_str()
                    .map(ToOwned::to_owned)
            }),
            duration_seconds: transcription_duration_seconds(transcription),
            output_format: Some(output_format),
            diarization_active: Some(request.voice_id || request.anonymous_diarize),
            provenance: Some(DaemonHistoryProvenance::Recorded),
            // Persist the per-segment timing so exports can rebuild SRT/VTT/JSON
            // later; the store derives the advertised `formats` from these so we
            // never claim a format the stored transcript cannot render.
            segments: transcription.segments.clone(),
            subtitle_cues: transcription.subtitle_cues.clone(),
            timeline_quality: transcription.timeline_quality,
            timeline_degraded_reason: transcription.timeline_degraded_reason.clone(),
            text: transcription.text.clone(),
        })
        .map_err(ApiError::History)?;
    if let Err(error) = prune_history_store(&store, document.preferences.history_retention) {
        eprintln!("openasr-server: could not prune transcription history (continuing): {error}");
    }
    Ok(Some(entry))
}

fn transcription_duration_seconds(transcription: &openasr_core::Transcription) -> Option<f32> {
    transcription
        .segments
        .iter()
        .map(|segment| segment.end)
        .filter(|end| end.is_finite() && *end >= 0.0)
        .max_by(|left, right| left.total_cmp(right))
}

// ── Request parsing ───────────────────────────────────────────────────────────

#[derive(Debug, Default, Deserialize)]
pub(crate) struct TranscriptionQuery {
    pub(crate) stream: Option<bool>,
}

#[derive(Debug)]
struct ReceivedUpload {
    file_name: Option<String>,
    temp: tempfile::TempPath,
}

/// Shared multipart file reception for file transcription and precise timeline.
async fn receive_uploaded_file(field: Field<'_>) -> Result<ReceivedUpload, ApiError> {
    let file_name = field.file_name().map(ToOwned::to_owned);
    let suffix = file_name
        .as_deref()
        .and_then(safe_extension_suffix)
        .unwrap_or_default();
    let temp = write_upload_temp_file_streaming(field, &suffix).await?;
    Ok(ReceivedUpload { file_name, temp })
}

/// Scalar fields parsed identically by file transcription and precise timeline.
/// The form structs stay separate; only their shared scalar decoding lives here.
#[derive(Debug, Default)]
struct CommonMultipartFields {
    transcription_id: Option<String>,
    language: Option<String>,
    execution_target: Option<ExecutionTarget>,
    response_format: Option<ResponseFormat>,
    return_speaker_embeddings: bool,
}

impl CommonMultipartFields {
    fn is_common_field(name: &str) -> bool {
        matches!(
            name,
            "transcription_id"
                | "language"
                | "execution_target"
                | "response_format"
                | "return_speaker_embeddings"
        )
    }

    fn ingest(&mut self, name: &str, value: &str) -> Result<(), ApiError> {
        match name {
            "transcription_id" => {
                let trimmed = value.trim();
                self.transcription_id = (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            "language" => {
                let trimmed = value.trim();
                self.language = (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            "execution_target" => {
                self.execution_target = Some(parse_execution_target_field(value)?);
            }
            "response_format" => {
                self.response_format =
                    Some(ResponseFormat::from_str(value).map_err(ApiError::Format)?);
            }
            "return_speaker_embeddings" => {
                self.return_speaker_embeddings =
                    parse_bool_field("return_speaker_embeddings", value)?;
            }
            _ => {}
        }
        Ok(())
    }
}

pub(crate) struct ParsedTranscriptionRequest {
    speaker_segmenter: Option<openasr_core::config::VoiceIdSegmenterPreference>,
    pub(crate) request: TranscriptionRequest,
    pub(crate) response_format: ResponseFormat,
    /// Optional client-supplied id for this transcription. When present, the
    /// handler registers a pause/cancel control under it so the
    /// `/v1/audio/transcriptions/{id}/{pause,resume,cancel}` endpoints can act on
    /// the in-flight run. Absent (older clients) keeps today's uncontrolled,
    /// run-to-completion behavior.
    pub(crate) transcription_id: Option<String>,
    /// `true` when the client sent `stream=true` as a multipart form field
    /// (OpenAI SDK semantics). The non-streaming handler rejects this fail
    /// closed: our SSE protocol is enabled by the `?stream=true` query
    /// parameter and emits OpenASR realtime events, not OpenAI
    /// `transcript.text.*` events, so silently ignoring the field would leave
    /// an OpenAI SDK streaming client hanging over a JSON body it never parses.
    pub(crate) stream_form_field: bool,
    uploaded_file: tempfile::TempPath,
}

impl ParsedTranscriptionRequest {
    pub(crate) fn into_file_job(
        self,
        runtime: ServerRuntime,
        distribution: DistributionContext,
        request_attempt_id: Option<openasr_core::RequestAttemptId>,
        request_receipt: Option<openasr_core::NativeExecutionReceiptCollector>,
    ) -> (FileTranscriptionJob, TranscriptionRequest, ResponseFormat) {
        let job = FileTranscriptionJob::new(
            runtime,
            distribution,
            self.uploaded_file,
            self.transcription_id,
            request_attempt_id,
            request_receipt,
        );
        (job, self.request, self.response_format)
    }

    pub(crate) fn apply_transcription_preferences(
        &mut self,
        remote_compute_client: bool,
        preferences: Option<&openasr_core::config::Preferences>,
    ) -> Result<(), ApiError> {
        apply_transcription_preferences(&mut self.request, preferences)?;
        // Explicit Auto is a local choice. Only omission inherits the daemon
        // default. Paired devices always use the daemon's segmenter policy.
        if !remote_compute_client && let Some(segmenter) = self.speaker_segmenter {
            self.request.voice_id_segmenter = segmenter;
        }
        Ok(())
    }
}

struct TranscriptionRequestBuilder {
    file_name: Option<String>,
    saw_file: bool,
    uploaded_file: Option<tempfile::TempPath>,
    common: CommonMultipartFields,
    stream: bool,
    model: Option<String>,
    task: Option<TranscriptionTask>,
    prompt: Option<String>,
    rumble: openasr_core::RumbleOptions,
    timestamp_granularities: Vec<String>,
    /// Optional request-layer timeline precision (`auto` / `always` / `off`).
    timeline_precision: Option<openasr_core::TimelinePrecisionPolicy>,
    diarize: bool,
    anonymous_diarize: bool,
    speaker_segmenter: Option<openasr_core::config::VoiceIdSegmenterPreference>,
    speaker_embedding_policy: Option<openasr_core::api::backend::SpeakerEmbeddingPolicy>,
    speakers: Option<u8>,
    punctuate: bool,
    segment_mode: Option<String>,
    chunk_seconds: Option<f32>,
    segment_overlap_seconds: Option<f32>,
    vad_threshold_db: Option<f32>,
    vad_min_silence_ms: Option<u32>,
    vad_padding_ms: Option<u32>,
    min_segment_seconds: Option<f32>,
    suppress_silent_slices: Option<bool>,
    phrase_bias_phrases: Vec<String>,
    hotword_boost: Option<f32>,
    phrase_bias_boost: Option<f32>,
    inference_threads: Option<u16>,
}

impl Default for TranscriptionRequestBuilder {
    fn default() -> Self {
        Self {
            file_name: None,
            saw_file: false,
            uploaded_file: None,
            common: CommonMultipartFields::default(),
            stream: false,
            model: None,
            task: None,
            prompt: None,
            rumble: Default::default(),
            timestamp_granularities: Vec::new(),
            timeline_precision: None,
            diarize: false,
            anonymous_diarize: false,
            speaker_segmenter: None,
            speaker_embedding_policy: None,
            speakers: None,
            // Auto-on, mirroring `TranscriptionRequest::new`'s default: this
            // form field is only a client-facing opt-out (the desktop
            // punctuation preference toggle), not the primary gate -- the
            // stage itself still requires `emits_punctuation == Some(false)`
            // and the FireRedPunc capability pack to be installed.
            punctuate: true,
            segment_mode: None,
            chunk_seconds: None,
            segment_overlap_seconds: None,
            vad_threshold_db: None,
            vad_min_silence_ms: None,
            vad_padding_ms: None,
            min_segment_seconds: None,
            suppress_silent_slices: None,
            phrase_bias_phrases: Vec::new(),
            hotword_boost: None,
            phrase_bias_boost: None,
            inference_threads: None,
        }
    }
}

impl TranscriptionRequestBuilder {
    async fn ingest_field(&mut self, field: Field<'_>) -> Result<(), ApiError> {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            let upload = receive_uploaded_file(field).await?;
            self.saw_file = true;
            self.file_name = upload.file_name;
            self.uploaded_file = Some(upload.temp);
            return Ok(());
        }
        if CommonMultipartFields::is_common_field(&name) {
            let value = field.text().await.map_err(ApiError::Multipart)?;
            return self.common.ingest(&name, &value);
        }
        match name.as_str() {
            "stream" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.stream = parse_bool_field("stream", &value)?;
            }
            "model" => {
                self.model = Some(field.text().await.map_err(ApiError::Multipart)?);
            }
            "task" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.task =
                    Some(TranscriptionTask::from_str(&value).map_err(ApiError::BadRequest)?);
            }
            "digits" | "filler" | "verbatim" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                let enabled = Some(parse_bool_field(&name, &value)?);
                match name.as_str() {
                    "digits" => self.rumble.digits = enabled,
                    "filler" => self.rumble.filler = enabled,
                    _ => self.rumble.verbatim = enabled,
                }
            }
            "prompt" => {
                self.prompt = Some(field.text().await.map_err(ApiError::Multipart)?);
            }
            "diarize" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.diarize = parse_bool_field("diarize", &value)?;
            }
            "anonymous_diarize" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.anonymous_diarize = parse_bool_field("anonymous_diarize", &value)?;
            }
            "speaker_segmenter" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.speaker_segmenter = Some(
                    serde_json::from_value(serde_json::Value::String(value)).map_err(|_| {
                        ApiError::BadRequest("Unknown speaker_segmenter.".to_string())
                    })?,
                );
            }
            "speaker_embedding_policy" => {
                use openasr_core::api::backend::SpeakerEmbeddingPolicy;
                if self.speaker_embedding_policy.is_some() {
                    return Err(ApiError::BadRequest(
                        "Duplicate speaker_embedding_policy.".into(),
                    ));
                }
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.speaker_embedding_policy = Some(match value.as_str() {
                    "strict" => SpeakerEmbeddingPolicy::Strict,
                    "best_effort" => SpeakerEmbeddingPolicy::BestEffort,
                    _ => {
                        return Err(ApiError::BadRequest(
                            "speaker_embedding_policy must be strict or best_effort.".into(),
                        ));
                    }
                });
            }
            "punctuate" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.punctuate = parse_bool_field("punctuate", &value)?;
            }
            "speakers" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                let speakers = parse_u32_field("speakers", &value)?;
                if speakers == 0 || speakers > u8::MAX as u32 {
                    return Err(ApiError::BadRequest(format!(
                        "Form field speakers must be between 1 and {}.",
                        u8::MAX
                    )));
                }
                self.speakers = Some(speakers as u8);
            }
            "timestamp_granularities" | "timestamp_granularities[]" => {
                self.timestamp_granularities
                    .push(field.text().await.map_err(ApiError::Multipart)?);
            }
            "timeline_precision" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.timeline_precision = Some(
                    value
                        .parse::<openasr_core::TimelinePrecisionPolicy>()
                        .map_err(ApiError::BadRequest)?,
                );
            }
            "segment_mode" => {
                self.segment_mode = Some(field.text().await.map_err(ApiError::Multipart)?);
            }
            "chunk_seconds" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.chunk_seconds = Some(parse_f32_field("chunk_seconds", &value)?);
            }
            "segment_overlap_seconds" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.segment_overlap_seconds =
                    Some(parse_f32_field("segment_overlap_seconds", &value)?);
            }
            "vad_threshold_db" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.vad_threshold_db = Some(parse_f32_field("vad_threshold_db", &value)?);
            }
            "vad_min_silence_ms" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.vad_min_silence_ms = Some(parse_u32_field("vad_min_silence_ms", &value)?);
            }
            "vad_padding_ms" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.vad_padding_ms = Some(parse_u32_field("vad_padding_ms", &value)?);
            }
            "min_segment_seconds" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.min_segment_seconds = Some(parse_f32_field("min_segment_seconds", &value)?);
            }
            "suppress_silent_slices" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.suppress_silent_slices =
                    Some(parse_bool_field("suppress_silent_slices", &value)?);
            }
            "hotword" | "phrase_bias" => {
                self.phrase_bias_phrases
                    .push(field.text().await.map_err(ApiError::Multipart)?);
            }
            "hotword_boost" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.hotword_boost = Some(parse_f32_field("hotword_boost", &value)?);
            }
            "phrase_bias_boost" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.phrase_bias_boost = Some(parse_f32_field("phrase_bias_boost", &value)?);
            }
            "inference_threads" => {
                let value = field.text().await.map_err(ApiError::Multipart)?;
                self.inference_threads = Some(parse_inference_threads_field(&value)?);
            }
            _ => {
                let _ = field.bytes().await.map_err(ApiError::Multipart)?;
            }
        }
        Ok(())
    }

    fn finish(
        self,
        backend: BackendKind,
        catalog: Option<&openasr_core::ModelCatalog>,
    ) -> Result<ParsedTranscriptionRequest, ApiError> {
        let Self {
            file_name,
            saw_file,
            uploaded_file,
            common,
            stream,
            model,
            task,
            prompt,
            rumble,
            timestamp_granularities,
            timeline_precision,
            diarize,
            anonymous_diarize,
            speaker_segmenter,
            speaker_embedding_policy,
            speakers,
            punctuate,
            segment_mode,
            chunk_seconds,
            segment_overlap_seconds,
            vad_threshold_db,
            vad_min_silence_ms,
            vad_padding_ms,
            min_segment_seconds,
            suppress_silent_slices,
            phrase_bias_phrases,
            hotword_boost,
            phrase_bias_boost,
            inference_threads,
        } = self;
        let CommonMultipartFields {
            transcription_id,
            language,
            execution_target,
            response_format,
            return_speaker_embeddings,
        } = common;
        let response_format = response_format.unwrap_or(ResponseFormat::Json);

        validate_timestamp_granularities(&timestamp_granularities)?;

        if diarize && anonymous_diarize {
            return Err(ApiError::BadRequest(
                "Choose either diarize or anonymous_diarize.".to_string(),
            ));
        }
        if speaker_segmenter.is_some() && !diarize && !anonymous_diarize {
            return Err(ApiError::BadRequest(
                "speaker_segmenter requires diarize=true or anonymous_diarize=true.".to_string(),
            ));
        }
        if speakers.is_some() && !diarize && !anonymous_diarize {
            return Err(ApiError::BadRequest(
                "Form field speakers requires diarize=true or anonymous_diarize=true.".to_string(),
            ));
        }
        if speaker_embedding_policy.is_some() && !return_speaker_embeddings {
            return Err(ApiError::BadRequest(
                "speaker_embedding_policy requires return_speaker_embeddings=true.".into(),
            ));
        }
        if return_speaker_embeddings && !diarize && !anonymous_diarize {
            return Err(ApiError::BadRequest(
                "Form field return_speaker_embeddings requires diarize=true or anonymous_diarize=true.".to_string(),
            ));
        }
        if return_speaker_embeddings && response_format != ResponseFormat::VerboseJson {
            return Err(ApiError::BadRequest(
                "return_speaker_embeddings requires response_format=verbose_json.".to_string(),
            ));
        }

        if !saw_file {
            return Err(ApiError::BadRequest(
                "Missing required form field: file".to_string(),
            ));
        }
        let Some(uploaded_file) = uploaded_file else {
            return Err(ApiError::BadRequest(
                "Missing required form field: file".to_string(),
            ));
        };

        let Some(model) = model else {
            return Err(ApiError::BadRequest(
                "Missing required form field: model".to_string(),
            ));
        };
        let normalized_model = model.trim();
        if normalized_model.is_empty() {
            return Err(ApiError::BadRequest(
                "Model form field must be a non-empty model id.".to_string(),
            ));
        }

        let model_id = resolve_and_validate_form_model_id(normalized_model, backend, catalog)?;
        let has_longform_fields = segment_mode.is_some()
            || chunk_seconds.is_some()
            || segment_overlap_seconds.is_some()
            || vad_threshold_db.is_some()
            || vad_min_silence_ms.is_some()
            || vad_padding_ms.is_some()
            || min_segment_seconds.is_some()
            || suppress_silent_slices.is_some();
        let longform = if backend == BackendKind::Native {
            build_native_longform_options_override(
                segment_mode.as_deref(),
                chunk_seconds,
                segment_overlap_seconds,
                vad_threshold_db,
                vad_min_silence_ms,
                vad_padding_ms,
                min_segment_seconds,
                suppress_silent_slices,
            )?
        } else if has_longform_fields {
            return Err(ApiError::BadRequest(
                "Longform segmentation fields are only supported with backend=native.".to_string(),
            ));
        } else {
            None
        };
        let phrase_bias =
            build_phrase_bias_config(&phrase_bias_phrases, hotword_boost, phrase_bias_boost)?;
        // `word_aligned` opts into the Qwen3-ForcedAligner-0.6B refinement tier
        // (see `--word-timestamps=aligned`); it also implies `word` so callers
        // do not have to pass both. The server never auto-installs the pack --
        // a missing pack fails the request closed (BackendError mapped to 400)
        // rather than silently falling back to approximate timestamps.
        let word_timestamps_refine = timestamp_granularities
            .iter()
            .any(|value| value.as_str() == "word_aligned");
        let word_timestamps = word_timestamps_refine
            || timestamp_granularities
                .iter()
                .any(|value| value.as_str() == "word");
        let uploaded_path: &Path = uploaded_file.as_ref();
        let needs_subtitle_export =
            matches!(response_format, ResponseFormat::Srt | ResponseFormat::Vtt);
        let mut request = TranscriptionRequest::new(uploaded_path.to_path_buf(), model_id)
            .with_language(language)
            .with_task(task)
            .with_rumble(rumble)
            .with_prompt(prompt)
            .with_longform(longform)
            .with_phrase_bias(phrase_bias)
            .with_inference_threads(inference_threads)
            .with_execution_target(execution_target)
            .with_word_timestamps(word_timestamps)
            .with_word_timestamps_refine(word_timestamps_refine)
            .with_needs_subtitle_export(needs_subtitle_export)
            .with_display_file_name(file_name)
            .with_voice_id(diarize)
            .with_anonymous_diarize(anonymous_diarize)
            .with_diarize_speakers(speakers)
            .with_return_speaker_embeddings(return_speaker_embeddings)
            .with_speaker_embedding_policy(speaker_embedding_policy.unwrap_or_default())
            .with_punctuation(punctuate);
        if let Some(timeline_precision) = timeline_precision {
            request = request.with_timeline_precision(timeline_precision);
        }

        Ok(ParsedTranscriptionRequest {
            speaker_segmenter,
            request,
            response_format,
            transcription_id,
            stream_form_field: stream,
            uploaded_file,
        })
    }
}

pub(crate) async fn parse_transcription_multipart(
    multipart: Result<Multipart, MultipartRejection>,
    backend: BackendKind,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Result<ParsedTranscriptionRequest, ApiError> {
    let mut multipart = multipart.map_err(ApiError::MultipartRejection)?;
    let mut builder = TranscriptionRequestBuilder::default();

    while let Some(field) = multipart.next_field().await.map_err(ApiError::Multipart)? {
        builder.ingest_field(field).await?;
    }

    builder.finish(backend, catalog)
}

// ── Model catalog / resolution helpers ───────────────────────────────────────

pub(crate) async fn http_upload_catalog(
    distribution: DistributionContext,
    backend: BackendKind,
) -> Result<(PathBuf, Option<openasr_core::ModelCatalog>), ApiError> {
    let home = distribution.openasr_home()?;
    if backend == BackendKind::Mock && distribution.catalog_source().is_some() {
        blocking_request(move || {
            let catalog = load_runtime_model_catalog(distribution.catalog_source(), &home)?;
            Ok((home, catalog))
        })
        .await
    } else {
        Ok((home, None))
    }
}

pub(crate) fn load_runtime_model_catalog(
    catalog_source: Option<CatalogSource<'_>>,
    home: &Path,
) -> Result<Option<openasr_core::ModelCatalog>, ApiError> {
    catalog_source
        .map(|source| resolve_runtime_catalog_for_source(source, home).map_err(ApiError::Catalog))
        .transpose()
}

pub(crate) fn validate_native_runtime_pack(
    pack_root: &Path,
) -> Result<openasr_core::NativeRuntimeModelAdapter, openasr_core::BackendError> {
    native_runtime_model_adapter_for_path(pack_root).ok_or_else(|| {
        openasr_core::BackendError::NativeFailClosed {
            reason:
                "could not verify and select a native model adapter from the selected runtime source"
                    .to_string(),
        }
    })
}

pub(crate) fn resolve_verified_native_runtime_model_identity(
    adapter: &openasr_core::NativeRuntimeModelAdapter,
    explicit_model_id_fallback: Option<&str>,
) -> Result<openasr_core::NativeRuntimeModelIdentity, openasr_core::BackendError> {
    let mut identity = adapter
        .verified_runtime_model_identity(explicit_model_id_fallback)
        .map_err(|error| openasr_core::BackendError::NativeFailClosed {
            reason: format!(
                "could not resolve native model id from verified runtime pack: {error}"
            ),
        })?;
    if is_retired_native_model_ref(&identity.model_id)
        && matches!(
            identity.source,
            NativeRuntimeModelIdSource::MetadataGgufKey { .. }
        )
        && let Ok(model_pack) = adapter.model_pack_ref(identity.model_id.clone())
        && let Some(stem) = model_pack.root.file_stem().and_then(|value| value.to_str())
    {
        let normalized_stem = stem.trim();
        if !normalized_stem.is_empty()
            && parse_model_ref(normalized_stem).is_ok()
            && !is_retired_native_model_ref(normalized_stem)
        {
            identity = openasr_core::NativeRuntimeModelIdentity {
                model_id: normalized_stem.to_string(),
                source: NativeRuntimeModelIdSource::RuntimeSourcePathStemFallback,
            };
        }
    }
    if is_retired_native_model_ref(&identity.model_id) {
        return Err(openasr_core::BackendError::NativeFailClosed {
            reason: format!(
                "model '{}' is a retired legacy metadata id and is not executable",
                identity.model_id
            ),
        });
    }
    Ok(identity)
}

pub(crate) fn resolve_and_validate_form_model_id(
    model: &str,
    backend: BackendKind,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Result<String, ApiError> {
    let registry = runtime_registry(catalog).map_err(ApiError::from)?;

    match backend {
        BackendKind::Mock => {
            let resolved = resolve_runtime_model_ref(&registry, catalog, model)
                .map_err(|error| ApiError::BadRequest(api_runtime_model_resolution_error(error)))?;
            Ok(resolved.model_id)
        }
        BackendKind::Native => {
            resolve_native_request_ref(model, "form field 'model'").map_err(ApiError::BadRequest)
        }
    }
}

/// Validate the request syntax without overriding a literal local pack identity.
pub(crate) fn resolve_native_request_ref(model: &str, field: &str) -> Result<String, String> {
    parse_model_ref(model)
        .map_err(|error| format!("Native backend requires a valid model id in {field}: {error}"))?;
    if is_retired_native_model_ref(model) {
        return Err(format!(
            "Model '{model}' is a retired legacy metadata id and is not executable in native mode."
        ));
    }
    Ok(model.to_owned())
}

pub(crate) fn load_default_native_alias_catalog(
    home: &Path,
) -> Result<openasr_core::ModelCatalog, CatalogError> {
    match openasr_core::load_verified_home_catalog(home)? {
        Some(catalog) => Ok(catalog),
        None => openasr_core::load_embedded_signed_catalog(home),
    }
}

pub(crate) fn load_native_alias_catalog(
    distribution: &DistributionContext,
) -> Result<Option<openasr_core::ModelCatalog>, ApiError> {
    let home = distribution.openasr_home()?;
    let catalog = match distribution.catalog_source() {
        Some(CatalogSource::Url(url)) => openasr_core::load_model_catalog_offline(url, &home),
        Some(CatalogSource::LocalFile { path, identity }) => {
            openasr_core::load_local_catalog_file_with_identity(path, identity, &home)
        }
        None => load_default_native_alias_catalog(&home),
    };
    catalog.map(Some).map_err(ApiError::Catalog)
}

/// Bind a catalog alias to the same verified pack generation that will execute.
pub(crate) fn resolve_verified_native_request_ref(
    adapter: &openasr_core::NativeRuntimeModelAdapter,
    model: &str,
    load_catalog: impl FnOnce() -> Result<Option<openasr_core::ModelCatalog>, ApiError>,
) -> Result<String, ApiError> {
    let mismatch = match validate_native_request_model(adapter, model) {
        Ok(()) => return Ok(model.to_owned()),
        Err(message) => ApiError::BadRequest(message),
    };
    // A missing or unverifiable catalog cannot establish an alias. Keep the
    // native model mismatch response rather than replacing it with a catalog
    // infrastructure error.
    let Ok(Some(catalog)) = load_catalog() else {
        return Err(mismatch);
    };
    let Ok(parsed) = parse_model_ref(model) else {
        return Err(mismatch);
    };
    let Some(entry) = catalog.resolve_public_model(&parsed.family) else {
        return Err(mismatch);
    };
    if entry.id == parsed.family {
        return Err(mismatch);
    }
    let (content_id, size_bytes) = adapter
        .verified_pack_content_identity()
        .map_err(native_asr_error_to_backend)
        .map_err(ApiError::Backend)?;
    let requested_quant = parsed.tag.as_deref().map(openasr_core::canonical_quant_tag);
    let Some(quant) = entry.quants.iter().find(|quant| {
        requested_quant.is_none_or(|tag| {
            tag == openasr_core::canonical_quant_tag(&quant.quant)
                || tag == openasr_core::canonical_quant_tag(&quant.suffix)
        }) && size_bytes == quant.size_bytes
            && content_id.strip_prefix("sha256:") == Some(quant.sha256.as_str())
    }) else {
        return Err(mismatch);
    };
    let canonical = if requested_quant.is_some() {
        format!(
            "{}:{}",
            entry.id,
            openasr_core::canonical_quant_tag(&quant.quant)
        )
    } else {
        entry.id.clone()
    };
    validate_native_request_model(adapter, &canonical).map_err(ApiError::BadRequest)?;
    Ok(canonical)
}

// Native model handling is intentionally two-phase: form parsing rejects invalid
// or retired ids, then runtime validation checks that the loaded pack matches.
pub(crate) fn validate_native_request_model(
    adapter: &openasr_core::NativeRuntimeModelAdapter,
    model: &str,
) -> Result<(), String> {
    let identity = resolve_verified_native_runtime_model_identity(adapter, Some(model))
        .map_err(|error| error.to_string())?;
    match identity.source {
        NativeRuntimeModelIdSource::ExplicitModelIdFallback => Ok(()),
        NativeRuntimeModelIdSource::MetadataGgufKey { .. }
        | NativeRuntimeModelIdSource::RuntimeSourcePathStemFallback => {
            // Compare against the already-normalized identity first. Retired
            // metadata ids may have been replaced with the verified pack's
            // safe path-stem fallback above; reopening the pack identity here
            // would compare against the retired spelling again and reject a
            // request that just matched. Only consult the content-bound
            // published-pack compatibility when ordinary normalized matching
            // did not succeed.
            if !openasr_core::native_runtime_model_refs_match(model, &identity.model_id)
                && !adapter
                    .verified_pack_matches_model_ref(model)
                    .map_err(|error| error.to_string())?
            {
                return Err(format!(
                    "Model '{}' does not match server native local runtime source id '{}' ({}).",
                    model,
                    identity.model_id,
                    openasr_core::describe_native_runtime_model_mismatch(model, &identity.model_id)
                ));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
fn native_model_refs_match(requested: &str, runtime_source_id: &str) -> bool {
    // Single source of truth for the bare-id / quant-alias matching contract;
    // the local tests below stay as a regression net over the same semantics.
    openasr_core::native_runtime_model_refs_match(requested, runtime_source_id)
}

/// Stable admission identity projected from the same verified pack generation
/// that will execute. This preserves the one-slot-per-logical-model contract
/// across aliases and pack replacement without reopening the path.
pub(crate) fn native_model_session_key(
    adapter: &openasr_core::NativeRuntimeModelAdapter,
) -> Result<String, ApiError> {
    let identity =
        resolve_verified_native_runtime_model_identity(adapter, None).map_err(ApiError::Backend)?;
    let model_ref = parse_model_ref(&identity.model_id).map_err(|error| {
        ApiError::Backend(openasr_core::BackendError::NativeFailClosed {
            reason: format!(
                "could not canonicalize native runtime model identity '{}': {error}",
                identity.model_id
            ),
        })
    })?;
    let quant = model_ref
        .tag
        .as_deref()
        .map(openasr_core::canonical_quant_tag)
        .map(|tag| format!(":{tag}"))
        .unwrap_or_default();
    Ok(format!("native:{}{quant}", model_ref.family))
}

// Bare ids of models that are *live* in the current catalog must never be
// listed here: a native pack legitimately carries its bare family id as
// metadata (packs burn no quant tag into `openasr.model.id` -- the "bare id
// contract" enforced by `native_model_refs_match`'s `(Some(_), None) => true`
// arm above), so blacklisting a live family's bare id makes every pack for
// that family fail closed. Only list ids that no longer resolve to a
// supported catalog family/tag combination at all.
pub(crate) fn is_retired_native_model_ref(value: &str) -> bool {
    matches!(
        value,
        "whisper-tiny:q4_0"
            | "whisper-base:q4_0"
            | "whisper-large-v3-turbo:q4_0"
            | "whisper-tiny.en:q5_1"
            | "sense-voice-small"
            | "sense-voice-small:onnx"
            | "whisper-tiny.en-q5_1"
            | "sense-voice-small-onnx"
    )
}

pub(crate) fn api_runtime_model_resolution_error(error: RuntimeModelResolutionError) -> String {
    match error {
        RuntimeModelResolutionError::Registry(ModelResolutionError::UnknownModel(model)) => {
            format!("Model '{model}' was not found in the registry. Run: openasr list")
        }
        RuntimeModelResolutionError::Catalog(CatalogError::UnknownModel { reference }) => {
            format!("Model '{reference}' was not found in the registry. Run: openasr list")
        }
        other => other.to_string(),
    }
}

#[cfg(test)]
mod native_model_ref_tests {
    use super::native_model_refs_match;

    #[test]
    fn native_model_refs_match_catalog_suffix_and_runtime_quant_aliases() {
        assert!(native_model_refs_match(
            "qwen3-asr-0.6b:q8",
            "qwen3-asr-0.6b:q8_0"
        ));
        assert!(native_model_refs_match(
            "qwen3-asr-0.6b:q4",
            "qwen3-asr-0.6b:q4_k"
        ));
        assert!(native_model_refs_match(
            "qwen3-asr-0.6b:q4_k_m",
            "qwen3-asr-0.6b:q4_k"
        ));
        assert!(!native_model_refs_match(
            "qwen3-asr-0.6b",
            "qwen3-asr-0.6b:q8_0"
        ));
        // Quant-pinned request vs the BARE runtime source id (a native pack's
        // openasr.model.id carries no quant): must match — the daemon resolves an
        // installed pull ref to "<id>:<quant>" and the loaded pack is that model.
        // Regression guard for dictation / live captions ("daemon source id" error).
        assert!(native_model_refs_match(
            "qwen3-asr-0.6b:q8_0",
            "qwen3-asr-0.6b"
        ));
    }

    #[test]
    fn native_model_refs_reject_wrong_family_or_tag() {
        assert!(!native_model_refs_match(
            "qwen3-asr-1.7b:q8",
            "qwen3-asr-0.6b:q8_0"
        ));
        assert!(!native_model_refs_match(
            "qwen3-asr-0.6b:typo",
            "qwen3-asr-0.6b:q8_0"
        ));
    }
}

/// Coverage for the disconnect-cancel safety net: `ActiveTranscriptionCleanup`
/// must cancel the control when dropped while still armed (simulating the
/// handler future being dropped mid-decode on a client disconnect), and must
/// not when disarmed first (the normal completion path).
#[cfg(test)]
mod active_transcription_cleanup_tests {
    use std::sync::Arc;

    use super::{
        ActiveTranscriptionCleanup, DistributionContext, DistributionRuntime, RemoteRuntimePolicy,
        register_active_transcription,
    };

    fn distribution_for_test() -> DistributionContext {
        DistributionContext::new(DistributionRuntime {
            openasr_home: None,
            catalog_url: None,
            catalog_local_override: None,
        })
    }

    #[test]
    fn drop_while_armed_cancels_control_and_clears_registry() {
        let distribution = distribution_for_test();
        let control = Arc::new(openasr_core::TranscriptionControl::new());
        assert!(distribution.try_register_transcription("txn-disconnect", Arc::clone(&control)));

        {
            let _cleanup = ActiveTranscriptionCleanup::new(
                None,
                distribution.clone(),
                RemoteRuntimePolicy::new(),
                "txn-disconnect".to_string(),
                Arc::clone(&control),
            );
            assert!(!control.is_canceled());
            // Dropped here without ever calling `disarm()`, exactly as happens
            // when a client disconnects and axum drops the handler future
            // before the decode call above it returns.
        }

        assert!(
            control.is_canceled(),
            "a disconnect before disarm must cancel the control so a paused/decoding worker thread wakes and exits"
        );
        assert!(
            distribution
                .transcription_control("txn-disconnect")
                .is_none()
        );
    }

    #[test]
    fn disarm_then_drop_does_not_cancel_but_still_clears_registry() {
        let distribution = distribution_for_test();
        let control = Arc::new(openasr_core::TranscriptionControl::new());
        assert!(distribution.try_register_transcription("txn-normal", Arc::clone(&control)));

        {
            let mut cleanup = ActiveTranscriptionCleanup::new(
                None,
                distribution.clone(),
                RemoteRuntimePolicy::new(),
                "txn-normal".to_string(),
                Arc::clone(&control),
            );
            cleanup.disarm();
            // Normal completion path: disarmed right after the decode call
            // returns, before this guard drops at the end of the handler.
        }

        assert!(
            !control.is_canceled(),
            "a normal completion must never fire a spurious cancel"
        );
        assert!(distribution.transcription_control("txn-normal").is_none());
    }

    #[test]
    fn duplicate_live_transcription_id_is_rejected_without_replacing_its_owner() {
        let distribution = distribution_for_test();
        let first = register_active_transcription(&distribution, "txn-duplicate", None).unwrap();

        let error = register_active_transcription(&distribution, "txn-duplicate", None)
            .expect_err("a live client id must have exactly one owner");
        assert!(matches!(error, super::ApiError::Conflict(_)));
        let registered = distribution
            .transcription_control("txn-duplicate")
            .expect("the original owner must remain registered");
        assert!(Arc::ptr_eq(&registered, &first));
    }

    #[test]
    fn paired_device_cannot_control_another_device_transcription() {
        assert!(super::caller_may_control_transcription(
            Some("device-a"),
            Some("device-a"),
            false
        ));
        assert!(!super::caller_may_control_transcription(
            Some("device-a"),
            Some("device-b"),
            false
        ));
        assert!(super::caller_may_control_transcription(
            Some("device-a"),
            Some("device-b"),
            true
        ));
        assert!(
            !super::caller_may_control_transcription(None, Some("device-b"), false),
            "a paired device must not control an operator-local job"
        );
        assert!(super::caller_may_control_transcription(None, None, false));
        assert!(super::caller_may_control_transcription(
            None,
            Some("device-b"),
            true
        ));
    }

    #[test]
    fn remote_compute_client_policy_remaps_diarize_and_drops_local_hardware() {
        let mut request =
            openasr_core::TranscriptionRequest::new("fixtures/jfk.wav", "whisper-tiny")
                .with_voice_id(true)
                .with_voice_id_segmenter(openasr_core::config::VoiceIdSegmenterPreference::Nemotron)
                .with_diarize_speakers(Some(2))
                .with_return_speaker_embeddings(true)
                .with_inference_threads(Some(8))
                .with_execution_target(Some(openasr_core::ExecutionTarget::Cpu));
        super::apply_remote_compute_client_request_policy(&mut request);
        assert!(!request.voice_id);
        assert!(request.anonymous_diarize);
        assert_eq!(
            request.voice_id_segmenter,
            openasr_core::config::VoiceIdSegmenterPreference::Auto
        );
        assert_eq!(request.diarize_speakers, Some(2));
        assert!(
            request.return_speaker_embeddings,
            "remote policy must not silently drop return_speaker_embeddings"
        );
        assert!(request.inference_threads.is_none());
        assert!(request.execution_target.is_none());
    }

    #[test]
    fn stale_cleanup_cannot_remove_a_different_control_owner() {
        let distribution = distribution_for_test();
        let current = Arc::new(openasr_core::TranscriptionControl::new());
        let stale = Arc::new(openasr_core::TranscriptionControl::new());
        assert!(distribution.try_register_transcription("txn-fenced", Arc::clone(&current)));

        assert!(!distribution.clear_transcription_if_current("txn-fenced", &stale));
        let registered = distribution
            .transcription_control("txn-fenced")
            .expect("a stale guard must not clear the current owner");
        assert!(Arc::ptr_eq(&registered, &current));
        assert!(distribution.clear_transcription_if_current("txn-fenced", &current));
    }
}

#[cfg(test)]
mod file_transcription_job_tests {
    use std::time::{Duration, Instant};

    use super::{ApiError, FileTranscriptionJob, write_upload_temp_file};
    use crate::{DistributionContext, DistributionRuntime, ServerAuth, ServerRuntime};

    fn distribution_for_test() -> DistributionContext {
        DistributionContext::new(DistributionRuntime {
            openasr_home: None,
            catalog_url: None,
            catalog_local_override: None,
        })
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn aborted_job_releases_registration_admission_and_upload_file() {
        let runtime = ServerRuntime::default();
        let distribution = distribution_for_test();
        let upload = write_upload_temp_file(b"mock wav bytes", ".wav").unwrap();
        let upload_path = upload.to_path_buf();
        let job = FileTranscriptionJob::new(
            runtime.clone(),
            distribution.clone(),
            upload,
            Some("disconnect-job".to_string()),
            None,
            None,
        );
        let task = tokio::spawn(async move {
            let auth = ServerAuth::disabled();
            let headers = Default::default();
            job.run(&auth, &headers, |_context| async move {
                std::future::pending::<Result<openasr_core::Transcription, ApiError>>().await
            })
            .await
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while runtime
            .native_execution
            .remote_policy()
            .file_running()
            .as_deref()
            != Some("disconnect-job")
        {
            assert!(!task.is_finished(), "job exited before admission");
            assert!(
                Instant::now() < deadline,
                "job must reach running admission"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            distribution
                .transcription_control("disconnect-job")
                .is_some()
        );
        assert!(upload_path.exists());

        task.abort();
        match task.await {
            Err(error) => assert!(error.is_cancelled()),
            Ok(_) => panic!("aborted job completed unexpectedly"),
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let policy = runtime.native_execution.remote_policy();
            if policy.file_running().is_none()
                && !policy.is_file_queued("disconnect-job")
                && !runtime.native_execution.has_active_sessions()
                && distribution
                    .transcription_control("disconnect-job")
                    .is_none()
                && !upload_path.exists()
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "disconnect left file job resources behind"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn unregistered_job_cancels_only_when_dropped_before_completion() {
        for disconnect in [true, false] {
            let job = FileTranscriptionJob::new(
                ServerRuntime::default(),
                distribution_for_test(),
                write_upload_temp_file(b"mock wav bytes", ".wav").unwrap(),
                None,
                None,
                None,
            );
            let (context_tx, context_rx) = tokio::sync::oneshot::channel();
            let task = tokio::spawn(async move {
                job.run(
                    &ServerAuth::disabled(),
                    &Default::default(),
                    |context| async move {
                        let _ = context_tx.send(context);
                        if disconnect {
                            std::future::pending::<()>().await;
                        }
                        Err(ApiError::BadRequest("finished".into()))
                    },
                )
                .await
            });
            let context = context_rx.await.unwrap();
            assert!(!context.is_canceled());
            if disconnect {
                task.abort();
            }
            let _ = task.await;
            assert_eq!(context.is_canceled(), disconnect);
        }
    }
}

// ── Multipart field parsers ───────────────────────────────────────────────────

pub(crate) fn parse_bool_field(name: &str, value: &str) -> Result<bool, ApiError> {
    match value {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(ApiError::BadRequest(format!(
            "Unsupported boolean value '{other}' for field '{name}'. Use true or false."
        ))),
    }
}

pub(crate) fn parse_f32_field(name: &str, value: &str) -> Result<f32, ApiError> {
    value.parse::<f32>().map_err(|error| {
        ApiError::BadRequest(format!(
            "Invalid float value '{value}' for field '{name}': {error}"
        ))
    })
}

pub(crate) fn parse_u32_field(name: &str, value: &str) -> Result<u32, ApiError> {
    value.parse::<u32>().map_err(|error| {
        ApiError::BadRequest(format!(
            "Invalid unsigned integer value '{value}' for field '{name}': {error}"
        ))
    })
}

pub(crate) fn parse_inference_threads_field(raw: &str) -> Result<u16, ApiError> {
    let value = parse_u32_field("inference_threads", raw)?;
    let threads = u16::try_from(value).map_err(|_| {
        ApiError::BadRequest(format!(
            "inference_threads must be between 1 and {MAX_INFERENCE_THREADS}."
        ))
    })?;
    if !(1..=MAX_INFERENCE_THREADS).contains(&threads) {
        return Err(ApiError::BadRequest(format!(
            "inference_threads must be between 1 and {MAX_INFERENCE_THREADS}."
        )));
    }
    Ok(threads)
}

pub(crate) const OPENASR_DEVICE_ENV: &str = "OPENASR_DEVICE";

/// Process-global `OPENASR_DEVICE` isolation for tests that read or write it.
#[cfg(test)]
pub(crate) struct OpenasrDeviceEnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    previous: Option<String>,
}

#[cfg(test)]
impl OpenasrDeviceEnvGuard {
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn set(value: &str) -> Self {
        let lock = Self::lock();
        let previous = std::env::var(OPENASR_DEVICE_ENV).ok();
        unsafe { std::env::set_var(OPENASR_DEVICE_ENV, value) };
        Self {
            _lock: lock,
            previous,
        }
    }

    pub(crate) fn unset() -> Self {
        let lock = Self::lock();
        let previous = std::env::var(OPENASR_DEVICE_ENV).ok();
        unsafe { std::env::remove_var(OPENASR_DEVICE_ENV) };
        Self {
            _lock: lock,
            previous,
        }
    }
}

#[cfg(test)]
impl Drop for OpenasrDeviceEnvGuard {
    fn drop(&mut self) {
        unsafe {
            match self.previous.take() {
                Some(value) => std::env::set_var(OPENASR_DEVICE_ENV, value),
                None => std::env::remove_var(OPENASR_DEVICE_ENV),
            }
        }
    }
}

pub(crate) fn parse_execution_target_field(raw: &str) -> Result<ExecutionTarget, ApiError> {
    ExecutionTarget::parse(raw).map_err(ApiError::BadRequest)
}

// ── Preferences / longform / phrase-bias ─────────────────────────────────────

pub(crate) fn load_transcription_preferences(
    home: &Path,
) -> Option<openasr_core::config::Preferences> {
    // A well-formed transcription request must not fail because the daemon's
    // on-disk preferences are unreadable or hold out-of-range values: degrade to
    // defaults (and log) rather than failing the request. The /v1/config
    // endpoint still surfaces the corruption for the user to fix.
    match load_config_document(home) {
        Ok(document) if document.preferences.validate().is_ok() => Some(document.preferences),
        Ok(_) => {
            eprintln!(
                "openasr-server: ignoring invalid daemon preferences for this transcription; using defaults"
            );
            None
        }
        Err(error) => {
            eprintln!(
                "openasr-server: ignoring unreadable daemon config for this transcription; using defaults: {error}"
            );
            None
        }
    }
}

pub(crate) fn apply_transcription_preferences(
    request: &mut TranscriptionRequest,
    preferences: Option<&openasr_core::config::Preferences>,
) -> Result<(), ApiError> {
    if let Some(preferences) = preferences {
        request.voice_id_segmenter = preferences.voice_id_segmenter;
        request
            .voice_id_embedder
            .clone_from(&preferences.voice_id_embedder);
        if request.inference_threads.is_none() {
            request.inference_threads = preferences.inference_threads;
        }
    }
    if openasr_core::backend_distribution::supervised_cpu_only() {
        request.execution_target = Some(ExecutionTarget::Cpu);
    } else if request.execution_target.is_none() {
        request.execution_target = Some(resolve_serve_execution_target(preferences)?);
    }
    Ok(())
}

/// Serve-level default: `OPENASR_DEVICE` wins over on-disk preferences, and is
/// applied even when the config file is missing or invalid.
pub(crate) fn resolve_serve_execution_target(
    preferences: Option<&openasr_core::config::Preferences>,
) -> Result<ExecutionTarget, ApiError> {
    if openasr_core::backend_distribution::supervised_cpu_only() {
        return Ok(ExecutionTarget::Cpu);
    }
    match std::env::var(OPENASR_DEVICE_ENV) {
        Ok(raw) if !raw.trim().is_empty() => parse_execution_target_field(raw.trim()),
        _ => Ok(preferences
            .map(|preferences| preferences.execution_target.clone())
            .unwrap_or_default()),
    }
}

pub(crate) fn parse_segment_mode(value: &str) -> Result<LongFormMode, ApiError> {
    match value {
        "off" => Ok(LongFormMode::Off),
        "auto" => Ok(LongFormMode::Auto),
        "fixed" => Ok(LongFormMode::Fixed),
        "energy" => Ok(LongFormMode::Energy),
        "vad" => Ok(LongFormMode::Vad),
        other => Err(ApiError::BadRequest(format!(
            "Unsupported segment_mode '{other}'. Use one of: off, auto, fixed, energy, vad."
        ))),
    }
}

pub(crate) fn build_native_longform_options(
    segment_mode: Option<&str>,
    chunk_seconds: Option<f32>,
    segment_overlap_seconds: Option<f32>,
    vad_threshold_db: Option<f32>,
    vad_min_silence_ms: Option<u32>,
    vad_padding_ms: Option<u32>,
    min_segment_seconds: Option<f32>,
    suppress_silent_slices: Option<bool>,
) -> Result<LongFormOptions, ApiError> {
    let mut options = LongFormOptions::default();
    if let Some(segment_mode) = segment_mode {
        options.mode = parse_segment_mode(segment_mode)?;
    }
    if let Some(chunk_seconds) = chunk_seconds {
        options.chunk_seconds = chunk_seconds;
    }
    if let Some(segment_overlap_seconds) = segment_overlap_seconds {
        options.overlap_seconds = segment_overlap_seconds;
    }
    if let Some(vad_threshold_db) = vad_threshold_db {
        options.energy_silence_threshold_db = vad_threshold_db;
    }
    if let Some(vad_min_silence_ms) = vad_min_silence_ms {
        options.vad.min_silence_duration_ms = vad_min_silence_ms;
    }
    if let Some(vad_padding_ms) = vad_padding_ms {
        options.padding_seconds = vad_padding_ms as f32 / 1000.0;
    }
    if let Some(min_segment_seconds) = min_segment_seconds {
        options.min_chunk_seconds = min_segment_seconds;
    }
    if let Some(suppress_silent_slices) = suppress_silent_slices {
        options.suppress_silent_slices = suppress_silent_slices;
    }
    options.validate().map_err(|error| {
        ApiError::BadRequest(format!(
            "Invalid longform segmentation configuration for native backend: {error}"
        ))
    })?;
    Ok(options)
}

pub(crate) fn build_native_longform_options_override(
    segment_mode: Option<&str>,
    chunk_seconds: Option<f32>,
    segment_overlap_seconds: Option<f32>,
    vad_threshold_db: Option<f32>,
    vad_min_silence_ms: Option<u32>,
    vad_padding_ms: Option<u32>,
    min_segment_seconds: Option<f32>,
    suppress_silent_slices: Option<bool>,
) -> Result<Option<LongFormOptions>, ApiError> {
    if segment_mode.is_none()
        && chunk_seconds.is_none()
        && segment_overlap_seconds.is_none()
        && vad_threshold_db.is_none()
        && vad_min_silence_ms.is_none()
        && vad_padding_ms.is_none()
        && min_segment_seconds.is_none()
        && suppress_silent_slices.is_none()
    {
        return Ok(None);
    }
    build_native_longform_options(
        segment_mode,
        chunk_seconds,
        segment_overlap_seconds,
        vad_threshold_db,
        vad_min_silence_ms,
        vad_padding_ms,
        min_segment_seconds,
        suppress_silent_slices,
    )
    .map(Some)
}

fn build_phrase_bias_config(
    phrases: &[String],
    hotword_boost: Option<f32>,
    phrase_bias_boost: Option<f32>,
) -> Result<Option<PhraseBiasConfig>, ApiError> {
    let boost = match (hotword_boost, phrase_bias_boost) {
        (Some(_), Some(_)) => {
            return Err(ApiError::BadRequest(
                "Use only one phrase bias boost field: hotword_boost or phrase_bias_boost."
                    .to_string(),
            ));
        }
        (Some(boost), None) | (None, Some(boost)) => Some(boost),
        (None, None) => None,
    };

    if phrases.is_empty() {
        if boost.is_some() {
            return Err(ApiError::BadRequest(
                "Phrase bias boost requires at least one hotword or phrase_bias field.".to_string(),
            ));
        }
        return Ok(None);
    }

    PhraseBiasConfig::from_phrases_with_default_boost(phrases.iter().cloned(), boost)
        .map(Some)
        .map_err(|error| {
            ApiError::BadRequest(format!("Invalid phrase bias request fields: {error}"))
        })
}

fn validate_timestamp_granularities(values: &[String]) -> Result<(), ApiError> {
    for value in values {
        match value.as_str() {
            "segment" | "word" | "word_aligned" => {}
            other => {
                return Err(ApiError::BadRequest(format!(
                    "Unsupported timestamp granularity '{other}'. Use one of: segment, word, word_aligned."
                )));
            }
        }
    }

    Ok(())
}

// ── Backend execution ─────────────────────────────────────────────────────────

/// Runs the native-runtime portion of a transcription after all audio-only
/// preparation has completed. The caller owns the blocking task, while this
/// helper keeps the permit scoped to the real native execution closure.
fn run_admitted_native_transcription<R>(
    model_session_permit: ModelSessionPermit,
    decode: impl FnOnce() -> Result<R, TranscriptionRuntimeError>,
) -> Result<R, TranscriptionRuntimeError> {
    let _model_session_permit = model_session_permit;
    decode()
}

#[cfg(test)]
mod admission_tests {
    use std::{
        num::NonZeroUsize,
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    use super::*;

    #[tokio::test]
    async fn admitted_native_decode_retains_capacity_after_owner_is_dropped() {
        let supervisor = NativeExecutionSupervisor::new(NonZeroUsize::new(1).unwrap());
        let model_identity = "native:test-decode-lifecycle";
        let permit = supervisor
            .try_acquire(model_identity)
            .expect("first native decode must acquire the model slot");
        let (started_sender, started_receiver) = mpsc::channel();
        let (release_sender, release_receiver) = mpsc::channel();
        let task = tokio::task::spawn_blocking(move || {
            run_admitted_native_transcription(permit, move || {
                started_sender
                    .send(())
                    .expect("test must observe the native execution boundary");
                release_receiver
                    .recv()
                    .expect("test must release the native decode");
                Ok(())
            })
        });

        started_receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("native decode must reach the admitted execution boundary");
        assert!(
            supervisor.try_acquire(model_identity).is_err(),
            "a second same-model request must be rejected while native execution runs"
        );

        // Dropping the async owner detaches `spawn_blocking`; it must not release
        // the permit before the real native decode closure exits.
        drop(task);
        assert!(
            supervisor.try_acquire(model_identity).is_err(),
            "a detached native decode must retain its model slot"
        );

        release_sender
            .send(())
            .expect("release the detached native decode");
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            if let Ok(permit) = supervisor.try_acquire(model_identity) {
                drop(permit);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "native model capacity must return after the decode exits"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
}

pub(crate) async fn transcribe_with_runtime(
    runtime: ServerRuntime,
    request: TranscriptionRequest,
    execution_context: Arc<openasr_core::RequestExecutionContext>,
) -> Result<openasr_core::Transcription, ApiError> {
    transcribe_with_runtime_and_catalog(runtime, request, execution_context, None).await
}

async fn transcribe_with_runtime_and_catalog(
    runtime: ServerRuntime,
    mut request: TranscriptionRequest,
    execution_context: Arc<openasr_core::RequestExecutionContext>,
    distribution: Option<DistributionContext>,
) -> Result<openasr_core::Transcription, ApiError> {
    let execution_receipt = execution_context.native_execution_receipt();
    match runtime.backend {
        BackendKind::Mock => {
            #[cfg(test)]
            {
                let deadline = Instant::now() + openasr_core::testing::take_mock_transcribe_delay();
                while Instant::now() < deadline {
                    if execution_context.is_canceled() {
                        return Err(ApiError::Backend(
                            openasr_core::BackendError::TranscriptionCanceled,
                        ));
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                if execution_context.is_canceled() {
                    return Err(ApiError::Backend(
                        openasr_core::BackendError::TranscriptionCanceled,
                    ));
                }
            }
            if execution_context.is_canceled() {
                return Err(ApiError::Backend(
                    openasr_core::BackendError::TranscriptionCanceled,
                ));
            }
            blocking_request(move || {
                #[cfg(test)]
                let _suppress = openasr_core::testing::SuppressMockTranscribeDelay::install();
                let input_path = request.input.file_path().ok_or_else(|| {
                    ApiError::BadRequest("transcription request has no audio file path".to_string())
                })?;
                let prepared =
                    prepare_audio_input(input_path, &AudioPreparationOptions::new(runtime.backend))
                        .map_err(ApiError::AudioPreparation)?;
                let mut request = request;
                request.input = TranscriptionInput::file(prepared.path());
                let word_timestamps = request.word_timestamps;
                let mut transcription =
                    openasr_core::api::backend::transcribe_with_mock_backend(request)
                        .map_err(ApiError::Backend)?;
                if execution_context.is_canceled() {
                    return Err(ApiError::Backend(
                        openasr_core::BackendError::TranscriptionCanceled,
                    ));
                }
                if word_timestamps {
                    add_segment_word_timestamps(&mut transcription);
                }
                Ok(transcription)
            })
            .await
        }
        BackendKind::Native => {
            tokio::task::spawn_blocking(move || {
                // Boot attestation publishes a new generation of this same
                // model. Wait before taking the snapshot, otherwise the first
                // request rejects its own pre-warmup snapshot as stale.
                let warmup_wait_started = Instant::now();
                crate::realtime::wait_while_native_warmup_in_flight_blocking(&runtime);
                let warmup_wait_duration = warmup_wait_started.elapsed();
                let served = runtime.resolve_served_native_pack()?.ok_or_else(|| {
                    ApiError::Backend(openasr_core::BackendError::NativeModelPackPathRejected {
                        reason: format!(
                            "Model '{}' is not installed. No models are installed on this server yet -- install one first (openasr pull {}, or via the model market).",
                            request.model_id, request.model_id
                        ),
                    })
                })?;
                let active_model = served.snapshot;
                let adapter = served.adapter;
                request.model_id = resolve_verified_native_request_ref(
                    &adapter,
                    &request.model_id,
                    || match distribution.as_ref() {
                        Some(distribution) => load_native_alias_catalog(distribution),
                        None => Ok(None),
                    },
                )?;
                // Audio normalization may run an external converter or decode a
                // full upload in process, but it does not touch a native model
                // runtime. Keep it outside the per-model admission window so
                // upload preparation cannot serialize an unrelated native session
                // for the same model.
                let decode_normalize_started = Instant::now();
                let input_path = request
                    .input
                    .file_path()
                    .ok_or_else(|| {
                        ApiError::BadRequest(
                            "transcription request has no audio file path".to_string(),
                        )
                    })?
                    .to_path_buf();
                let prepared = prepare_audio_input(
                    &input_path,
                    &AudioPreparationOptions::new(runtime.backend)
                        .with_ffmpeg_bin(runtime.ffmpeg_bin.clone())
                        .with_ffmpeg_bin_explicit(runtime.ffmpeg_bin_explicit)
                        .with_native_non_wav_conversion(true),
                )
                .map_err(ApiError::AudioPreparation);
                let decode_normalize_duration = decode_normalize_started.elapsed();
                openasr_core::stage_timing::log_stage(
                    "http_transcription",
                    "decode_normalize",
                    decode_normalize_duration,
                );
                if let Some(receipt) = execution_receipt.as_ref() {
                    receipt.record_phase_duration(
                        openasr_core::RequestExecutionPhase::DecodeNormalize,
                        decode_normalize_duration,
                    );
                }
                let prepared = prepared?;
                let resolved_route =
                    resolve_execution_route_for_target(request.execution_target.clone())
                        .map_err(ApiError::Backend)?;
                let model_session_key = native_model_session_key(&adapter)?;
                let admission_wait_started = Instant::now();
                let admitted_execution = runtime
                    .acquire_native_execution_for_snapshot(
                        &active_model,
                        &model_session_key,
                        resolved_route.as_ref(),
                        NativeAdmissionKind::File,
                        execution_context.request_id.as_deref(),
                    );
                let admission_wait_duration = warmup_wait_duration + admission_wait_started.elapsed();
                openasr_core::stage_timing::log_stage(
                    "http_transcription",
                    "admission_wait",
                    admission_wait_duration,
                );
                if let Some(receipt) = execution_receipt.as_ref() {
                    receipt.record_phase_duration(
                        openasr_core::RequestExecutionPhase::AdmissionWait,
                        admission_wait_duration,
                    );
                }
                let (model_session_permit, activity_guard) =
                    admitted_execution?.into_parts();
                let compute_started = Instant::now();
                let compute_result = run_admitted_native_transcription(model_session_permit, move || {
                    // Admission entered native activity atomically with the
                    // active-snapshot check. Keep that guard alive through the
                    // whole synchronous decode; the idle reaper cannot unload
                    // either during setup or under this compute.
                    let _activity_guard = activity_guard;
                    let mut request = request;
                    request.input = TranscriptionInput::file(prepared.path());
                    let word_timestamps = request.word_timestamps;
                    let model_pack = adapter
                        .model_pack_ref(request.model_id.clone())
                        .map_err(native_asr_error_to_backend)
                        .map_err(TranscriptionRuntimeError::Backend)?;
                    let hardware_target =
                        native_hardware_target_from_execution_target(request.execution_target.clone());
                    let offline_request = NativeAsrOfflineRequest::from(request)
                        // The source audio's real format for the `stage=request_context`
                        // log line -- `prepared.original()` is the pre-normalization
                        // probe (WAV fmt chunk) or decode (other recognized formats)
                        // result; `None` when this pipeline could not determine it
                        // (unrecognized extension, or a format only the external
                        // ffmpeg/afconvert fallback handles).
                        .with_source_audio_format(
                            prepared.original().sample_rate_hz,
                            prepared.original().channels,
                        )
                        // Extension only, off the upload's own temp file (which
                        // preserves the client's original extension via
                        // `safe_extension_suffix` -- see `ingest_field` above); never
                        // the client-supplied file name/stem itself.
                        .with_source_container(prepared.original().extension.clone())
                        // Lets the native backend decode straight from the in-process
                        // symphonia decode's in-memory samples (uploads are almost
                        // always a non-WAV/non-conformant container) instead of
                        // re-reading the prepared file from disk -- see
                        // `PreparedAudioInput::shared_samples`.
                        .with_prepared_samples(prepared.shared_samples())
                        // Explicit cancel/pause/resume context for the whole
                        // synchronous decode call below -- never a thread-local.
                        .with_execution_context(Arc::clone(&execution_context));
                    let executor = NativeBackendExecutor::new(Arc::clone(
                        runtime.native_execution.execution_services(),
                    ));
                    let mut transcription = NativeAsrExecutor::transcribe(
                        &executor,
                        &adapter,
                        &model_pack,
                        hardware_target,
                        offline_request,
                    )
                    .map_err(native_asr_error_to_backend)
                    .map_err(TranscriptionRuntimeError::Backend)?;
                    // The decode above only returns `Ok` after the model runtime is
                    // built (or reused) and actually ran, so this is the resident
                    // signal `/health`'s `model_resident` field reads -- see
                    // `idle_activity::native_model_is_resident`.
                    crate::idle_activity::mark_native_model_warm(
                        active_model.residency_key(),
                    );
                    if word_timestamps {
                        add_segment_word_timestamps(&mut transcription);
                    }
                    drop(prepared);
                    Ok::<_, TranscriptionRuntimeError>(transcription)
                });
                let compute_duration = compute_started.elapsed();
                openasr_core::stage_timing::log_stage(
                    "http_transcription",
                    "compute",
                    compute_duration,
                );
                if let Some(receipt) = execution_receipt.as_ref() {
                    receipt.record_phase_duration(
                        openasr_core::RequestExecutionPhase::Compute,
                        compute_duration,
                    );
                }
                compute_result.map_err(ApiError::from)
            })
            .await
            .map_err(ApiError::BackendJoin)?
        }
    }
}

pub(crate) fn native_hardware_target_from_execution_target(
    target: Option<ExecutionTarget>,
) -> NativeAsrHardwareTarget {
    match target.unwrap_or_default() {
        ExecutionTarget::Auto => NativeAsrHardwareTarget::Auto,
        ExecutionTarget::Cpu => NativeAsrHardwareTarget::Cpu,
        ExecutionTarget::Accelerated | ExecutionTarget::Device(_) => {
            NativeAsrHardwareTarget::Accelerated
        }
    }
}

/// Resolve the request-level execution route used for admission / worker
/// isolation. Coarse auto/cpu/accelerated stay ranked as before; a physical
/// GPU id pins one enumerated device and is fail-closed on miss.
pub(crate) fn resolve_execution_route_for_target(
    target: Option<ExecutionTarget>,
) -> Result<Option<openasr_core::ResolvedExecutionRoute>, openasr_core::BackendError> {
    let request =
        openasr_core::ExecutionRouteRequest::from_execution_target(target.unwrap_or_default());
    let inventory =
        openasr_core::enumerate_compute_devices_from_ggml(&openasr_core::ggml_available_devices());
    match openasr_core::resolve_execution_route(&request, &inventory) {
        Ok(route) => Ok(Some(route)),
        Err(openasr_core::ExecutionRouteError::AcceleratedUnavailable) => {
            // Coarse accelerated requests still fail closed later at backend
            // preference conversion; admission keeps the model-only key so a
            // missing GPU does not invent a fake device slot.
            Ok(None)
        }
        Err(error) => Err(backend_error_from_execution_route(error)),
    }
}

pub(crate) fn backend_error_from_execution_route(
    error: openasr_core::ExecutionRouteError,
) -> openasr_core::BackendError {
    openasr_core::BackendError::from_execution_route_error(error)
}

fn native_asr_error_to_backend(error: NativeAsrError) -> openasr_core::BackendError {
    match error {
        NativeAsrError::PhraseBiasUnsupportedByModel {
            adapter,
            model_family,
        } => openasr_core::BackendError::PhraseBiasUnsupportedByModel {
            adapter,
            model_family,
        },
        NativeAsrError::ExecutionDeviceNotFound { detail } => {
            openasr_core::BackendError::ExecutionDeviceNotFound { detail }
        }
        NativeAsrError::ExecutionDeviceNotAddressable { detail } => {
            openasr_core::BackendError::ExecutionDeviceNotAddressable { detail }
        }
        NativeAsrError::ExecutionDeviceInitFailed { detail } => {
            openasr_core::BackendError::ExecutionDeviceInitFailed { detail }
        }
        error => openasr_core::BackendError::NativeFailClosed {
            reason: error.to_string(),
        },
    }
}

// ── Upload helpers ────────────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) fn write_upload_temp_file(
    bytes: &[u8],
    suffix: &str,
) -> Result<tempfile::TempPath, ApiError> {
    use std::io::Write;
    let mut file = tempfile::Builder::new()
        .prefix("openasr-upload-")
        .suffix(suffix)
        .tempfile()
        .map_err(ApiError::TempFile)?;
    file.write_all(bytes).map_err(ApiError::TempFile)?;
    file.flush().map_err(ApiError::TempFile)?;
    Ok(file.into_temp_path())
}

pub(crate) async fn create_upload_file(
    prefix: &'static str,
    suffix: String,
) -> Result<(tokio::fs::File, tempfile::TempPath), ApiError> {
    let (file, path) = blocking_request(move || {
        tempfile::Builder::new()
            .prefix(prefix)
            .suffix(&suffix)
            .tempfile()
            .map(tempfile::NamedTempFile::into_parts)
            .map_err(ApiError::TempFile)
    })
    .await?;
    Ok((tokio::fs::File::from_std(file), path))
}

/// Streams a multipart `file` field straight to a temp file, one chunk at a
/// time, instead of buffering the whole upload in memory first. This is what
/// lets `/v1/audio/transcriptions` accept multi-gigabyte recordings under
/// `MAX_TRANSCRIPTION_UPLOAD_BYTES` with O(chunk) memory instead of O(file):
/// the previous `field.bytes()` path held the entire upload in a `Bytes`
/// buffer before ever touching disk.
pub(crate) async fn write_upload_temp_file_streaming(
    mut field: Field<'_>,
    suffix: &str,
) -> Result<tempfile::TempPath, ApiError> {
    use tokio::io::AsyncWriteExt;
    let (mut file, path) = create_upload_file("openasr-upload-", suffix.to_owned()).await?;
    let temp_dir = path.parent().map(Path::to_path_buf);

    // Fail closed before writing a single byte if headroom is already low.
    let dir = temp_dir.clone();
    blocking_request(move || check_temp_dir_headroom(dir.as_deref())).await?;

    let mut since_last_check: u64 = 0;
    while let Some(chunk) = field.chunk().await.map_err(ApiError::Multipart)? {
        since_last_check = since_last_check.saturating_add(chunk.len() as u64);
        if since_last_check >= DISK_SPACE_CHECK_INTERVAL_BYTES {
            since_last_check = 0;
            let dir = temp_dir.clone();
            blocking_request(move || check_temp_dir_headroom(dir.as_deref())).await?;
        }
        file.write_all(&chunk).await.map_err(ApiError::TempFile)?;
    }
    file.flush().await.map_err(ApiError::TempFile)?;
    Ok(path)
}

/// Fails closed with a 507 if the temp directory's volume has dropped below
/// [`MIN_FREE_DISK_HEADROOM_BYTES`] free. `None` (probe unsupported on this
/// platform, or no temp dir to check) stays permissive, matching how
/// `pull.rs`'s `ensure_available_space` treats an unknown probe.
fn check_temp_dir_headroom(temp_dir: Option<&Path>) -> Result<(), ApiError> {
    let Some(dir) = temp_dir else {
        return Ok(());
    };
    check_disk_headroom_bytes(openasr_core::available_disk_space_bytes(dir))
}

/// Pure decision function split out from `check_temp_dir_headroom` so the
/// insufficient-space branch can be unit tested by injecting an `available_bytes`
/// value directly, without needing to actually fill a disk.
fn check_disk_headroom_bytes(available_bytes: Option<u64>) -> Result<(), ApiError> {
    match available_bytes {
        Some(available) if available < MIN_FREE_DISK_HEADROOM_BYTES => {
            Err(ApiError::InsufficientDiskSpace(format!(
                "Not enough free disk space to receive this upload: {} MB free on the upload temporary volume, \
                 need at least {} MB headroom. Free up space on that volume and retry.",
                available / (1024 * 1024),
                MIN_FREE_DISK_HEADROOM_BYTES / (1024 * 1024),
            )))
        }
        _ => Ok(()),
    }
}

/// Longest extension this preserves onto the upload's temp-file suffix. Every
/// audio/video extension `openasr_core::recognized_audio_extensions()` names
/// today is 4 characters or fewer (`webm`, `aiff`, ...); this bound exists
/// only to keep a client-controlled string out of a filesystem path
/// unbounded, not to encode which formats are supported (see this function's
/// doc comment for why those two concerns are deliberately separate).
const MAX_PRESERVED_EXTENSION_LEN: usize = 8;

/// The suffix (including the leading dot) to give the upload's temp file, so
/// the probing/decoding pipeline downstream (`openasr_core::prepare_audio_input`)
/// sees the same extension the client's own filename carried, whether or not
/// that extension is one this build actually knows how to decode.
///
/// This is deliberately *not* gated on `openasr_core::recognized_audio_extensions()`
/// (an earlier version of this function was): that whitelist answers "can we
/// decode this", not "is this string safe to put in a temp-file name", and
/// conflating the two silently stripped the extension off any upload whose
/// format this build did not yet recognize (or a client-chosen extension that
/// happened not to be on the list for an unrelated reason) before the file
/// ever reached the probe stage. The prepared-audio error path then reported
/// "the file has no extension" for those uploads -- true of the temp file by
/// that point, but false of what the client actually sent, and actively
/// misleading (a user renaming their file did nothing, since the extension
/// itself was never the problem). Extension recognition still fully governs
/// *decoding* (`RECOGNIZED_EXTENSIONS` in `openasr_core::audio::types`); this
/// function only governs what string is safe to echo into a filesystem path.
///
/// Safety here is a plain filesystem/charset concern: `Path::extension()` on
/// the client's file-name basename (see the note on `..`/`/` below) already
/// cannot contain a path separator, so the only remaining risks are length
/// (bounded by `MAX_PRESERVED_EXTENSION_LEN`) and exotic bytes (bounded by
/// requiring ASCII alphanumerics). A client-chosen extension outside that
/// charset (or an upload with no extension at all) still loses its suffix --
/// and the resulting "no extension" report is accurate for those, unlike the
/// whitelist-driven version this replaces.
///
/// `pub(crate)` so `voice_id.rs`'s `stream_voice_id_source` shares this same
/// length-safe, case-normalized suffix derivation for its `source_audio`
/// uploads instead of keeping a second, weaker copy.
pub(crate) fn safe_extension_suffix(file_name: &str) -> Option<String> {
    let extension = std::path::Path::new(file_name)
        .file_name()
        .map(std::path::Path::new)
        .and_then(std::path::Path::extension)
        .and_then(std::ffi::OsStr::to_str)?
        .to_ascii_lowercase();
    let is_safe = !extension.is_empty()
        && extension.len() <= MAX_PRESERVED_EXTENSION_LEN
        && extension
            .chars()
            .all(|character| character.is_ascii_alphanumeric());
    is_safe.then(|| format!(".{extension}"))
}

#[cfg(test)]
mod native_runtime_tests {
    use std::fs;

    use axum::{
        Extension,
        extract::{FromRequest, Path as AxumPath},
        http::HeaderMap,
        response::{IntoResponse, Response},
    };

    use super::{
        ParsedTranscriptionRequest, check_disk_headroom_bytes, native_asr_error_to_backend,
        parse_bool_field, parse_transcription_multipart, safe_extension_suffix,
        write_upload_temp_file,
    };

    /// Builds a real, well-formed multipart body for the `file`+`model`
    /// fields and runs it through the actual `axum::extract::Multipart`
    /// extractor (not a hand-rolled stand-in), then through
    /// `parse_transcription_multipart` -- the same two steps a real upload
    /// goes through -- so the resulting `ParsedTranscriptionRequest.request.input`
    /// reflects exactly what the server would hand to `prepare_audio_input`.
    async fn parse_uploaded_file(file_name: &str, bytes: &[u8]) -> ParsedTranscriptionRequest {
        parse_uploaded_file_with_fields(file_name, bytes, &[])
            .await
            .unwrap()
    }

    async fn parse_uploaded_file_with_fields(
        file_name: &str,
        bytes: &[u8],
        fields: &[(&str, &str)],
    ) -> Result<ParsedTranscriptionRequest, super::ApiError> {
        let boundary = "openasr-extension-test-boundary";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(bytes);
        for (key, value) in fields {
            body.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}").as_bytes());
        }
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-large-v3-turbo\r\n--{boundary}--\r\n"
            )
            .as_bytes(),
        );

        let request = axum::http::Request::builder()
            .method("POST")
            .header(
                axum::http::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(axum::body::Body::from(body))
            .unwrap();
        let multipart = axum::extract::Multipart::from_request(request, &())
            .await
            .expect("a well-formed multipart body must extract");

        parse_transcription_multipart(Ok(multipart), openasr_core::BackendKind::Mock, None).await
    }

    #[tokio::test]
    async fn explicit_auto_overrides_the_host_only_for_local_file_uploads() {
        use openasr_core::config::{Preferences, VoiceIdSegmenterPreference::*};
        let host = Preferences {
            voice_id_segmenter: Nemotron,
            ..Default::default()
        };
        for (choice, remote, expected) in [
            (None, false, Nemotron),
            (Some("auto"), false, Auto),
            (Some("auto"), true, Nemotron),
            (Some("segmentation_3_0"), true, Nemotron),
        ] {
            let mut fields = vec![("anonymous_diarize", "true")];
            if let Some(choice) = choice {
                fields.push(("speaker_segmenter", choice));
            }
            let mut parsed = parse_uploaded_file_with_fields("sample.wav", b"test", &fields)
                .await
                .unwrap();
            if remote {
                super::apply_remote_compute_client_request_policy(&mut parsed.request);
            }
            parsed
                .apply_transcription_preferences(remote, Some(&host))
                .unwrap();
            assert_eq!(parsed.request.voice_id_segmenter, expected);
        }
    }

    #[tokio::test]
    async fn speaker_embedding_policy_is_explicit_and_cannot_enable_export() {
        use openasr_core::api::backend::SpeakerEmbeddingPolicy;
        let policy = "speaker_embedding_policy";
        let mut fields = vec![("diarize", "true"), ("response_format", "verbose_json")];
        fields.push((policy, "best_effort"));
        assert!(
            parse_uploaded_file_with_fields("a.wav", b"test", &fields)
                .await
                .is_err()
        );
        fields.pop();
        fields.push(("return_speaker_embeddings", "true"));
        for (value, expected) in [
            (None, SpeakerEmbeddingPolicy::Strict),
            (Some("strict"), SpeakerEmbeddingPolicy::Strict),
            (Some("best_effort"), SpeakerEmbeddingPolicy::BestEffort),
        ] {
            let mut form = fields.clone();
            if let Some(value) = value {
                form.push((policy, value));
            }
            let request = parse_uploaded_file_with_fields("a.wav", b"test", &form)
                .await
                .unwrap()
                .request;
            assert_eq!(request.speaker_embedding_policy, expected);
            assert!(super::reject_device_token_speaker_embeddings(&request, true).is_err());
            assert!(super::reject_streaming_speaker_embeddings(&request).is_err());
        }
        fields.push((policy, "invalid"));
        assert!(
            parse_uploaded_file_with_fields("a.wav", b"test", &fields)
                .await
                .is_err()
        );
        fields.pop();
        fields.extend([(policy, "strict"), (policy, "best_effort")]);
        assert!(
            parse_uploaded_file_with_fields("a.wav", b"test", &fields)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn anonymous_nemotron_request_survives_daemon_defaults_without_name_lookup() {
        let mut parsed = parse_uploaded_file_with_fields(
            "sample.wav",
            b"test",
            &[
                ("anonymous_diarize", "true"),
                ("speaker_segmenter", "nemotron-3-diarization"),
                ("response_format", "verbose_json"),
                ("return_speaker_embeddings", "true"),
            ],
        )
        .await
        .unwrap();
        parsed
            .apply_transcription_preferences(false, Some(&Default::default()))
            .unwrap();
        assert_eq!(
            parsed.request.voice_id_segmenter,
            openasr_core::config::VoiceIdSegmenterPreference::Nemotron
        );
        assert!(parsed.request.anonymous_diarize);
        assert!(!parsed.request.voice_id);
        assert!(parsed.request.return_speaker_embeddings);
        assert!(super::reject_device_token_speaker_embeddings(&parsed.request, true).is_err());
        assert!(
            parse_uploaded_file_with_fields(
                "sample.wav",
                b"test",
                &[("anonymous_diarize", "true"), ("diarize", "true")]
            )
            .await
            .is_err()
        );
    }

    /// Regression test for the "the file has no extension" report that was a
    /// lie for any upload extension this build had not yet whitelisted: the
    /// server used to derive the upload's temp-file suffix from
    /// `openasr_core::recognized_audio_extensions()`, so a client-supplied
    /// extension outside that list (whether genuinely unsupported or simply
    /// not yet added, e.g. `aac` before it was) never reached the physical
    /// temp file, and `probe_audio_input` then reported no extension at all --
    /// not merely an unrecognized one. `.xyzaudio` here is deliberately not
    /// (and never will be) in `RECOGNIZED_EXTENSIONS`, isolating the fix (the
    /// extension must survive onto disk) from `RECOGNIZED_EXTENSIONS` growing
    /// over time.
    #[tokio::test]
    async fn uploaded_file_with_an_unrecognized_extension_still_reaches_the_probe_stage() {
        let parsed = parse_uploaded_file("voice.xyzaudio", b"not real audio bytes").await;

        let input_path = parsed.request.input.file_path().unwrap();
        assert_eq!(
            input_path.extension().and_then(|ext| ext.to_str()),
            Some("xyzaudio"),
            "the temp file must keep the client's real extension"
        );

        let info = openasr_core::probe_audio_input(input_path).unwrap();
        assert_eq!(info.extension.as_deref(), Some("xyzaudio"));
        assert!(!info.recognized_extension);

        let error = openasr_core::prepare_audio_input(
            input_path,
            &openasr_core::AudioPreparationOptions::new(openasr_core::BackendKind::Native)
                .with_native_non_wav_conversion(true),
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("extension .xyzaudio is not recognized"),
            "error must name the real extension instead of claiming there is none: {message}"
        );
        assert!(!message.contains("the file has no extension"));
    }

    /// The user-facing symptom this whole fix targets: a bare-ADTS `.aac`
    /// upload (WeChat voice messages and many other recorders emit exactly
    /// this, not an m4a/mp4 container) must decode end to end -- multipart
    /// upload, temp-file extension preserved, in-process symphonia decode --
    /// not merely stop erroring.
    #[tokio::test]
    async fn uploaded_aac_file_decodes_end_to_end_through_the_real_upload_path() {
        let fixture = fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../openasr-core/tests/fixtures/tone_mono.aac"),
        )
        .unwrap();

        let parsed = parse_uploaded_file("voice-message.aac", &fixture).await;
        let input_path = parsed.request.input.file_path().unwrap();
        assert_eq!(
            input_path.extension().and_then(|ext| ext.to_str()),
            Some("aac")
        );

        let prepared = openasr_core::prepare_audio_input(
            input_path,
            &openasr_core::AudioPreparationOptions::new(openasr_core::BackendKind::Native)
                .with_native_non_wav_conversion(true),
        )
        .expect("a real bare-ADTS .aac upload must decode via the in-process symphonia path");

        assert_eq!(prepared.original().sample_rate_hz, Some(16_000));
        assert_eq!(prepared.original().channels, Some(1));
    }

    #[test]
    fn native_phrase_bias_error_maps_to_specific_backend_error() {
        let error = native_asr_error_to_backend(
            openasr_core::NativeAsrError::PhraseBiasUnsupportedByModel {
                adapter: "ggml-family-xasr-zipformer-runtime-v1".to_string(),
                model_family: "xasr-zipformer".to_string(),
            },
        );

        match error {
            openasr_core::BackendError::PhraseBiasUnsupportedByModel {
                adapter,
                model_family,
            } => {
                assert_eq!(adapter, "ggml-family-xasr-zipformer-runtime-v1");
                assert_eq!(model_family, "xasr-zipformer");
            }
            other => panic!("expected PhraseBiasUnsupportedByModel, got {other:?}"),
        }
    }

    #[test]
    fn upload_temp_file_preserves_safe_audio_extension_and_bytes() {
        let temp_path = write_upload_temp_file(b"mock wav bytes", ".wav").unwrap();
        let path = temp_path.to_path_buf();

        assert_eq!(path.extension().and_then(|ext| ext.to_str()), Some("wav"));
        assert_eq!(fs::read(&path).unwrap(), b"mock wav bytes");
        drop(temp_path);
        assert!(!path.exists());
    }

    #[test]
    fn upload_temp_file_is_readable_while_delete_guard_is_alive() {
        let temp_path = write_upload_temp_file(b"backend readable bytes", ".wav").unwrap();
        let path: &std::path::Path = temp_path.as_ref();

        assert_eq!(fs::read(path).unwrap(), b"backend readable bytes");
    }

    #[test]
    fn safe_extension_suffix_allows_known_audio_extensions_case_insensitively() {
        assert_eq!(safe_extension_suffix("sample.WAV").as_deref(), Some(".wav"));
        assert_eq!(
            safe_extension_suffix("recording.final.FlAc").as_deref(),
            Some(".flac")
        );
        assert_eq!(safe_extension_suffix("clip.webm").as_deref(), Some(".webm"));
    }

    /// A client-chosen extension this build does not (yet) recognize as
    /// decodable must still reach the temp file -- and therefore the probe
    /// stage -- unmodified, so a later "unsupported input" error can name the
    /// real extension instead of lying that the file had none. Recognizing an
    /// extension as *decodable* is `openasr_core::recognized_audio_extensions()`'s
    /// job (see `RECOGNIZED_EXTENSIONS` in `openasr_core::audio::types`), not
    /// this function's.
    #[test]
    fn safe_extension_suffix_preserves_extensions_this_build_does_not_decode() {
        assert_eq!(safe_extension_suffix("voice.aac").as_deref(), Some(".aac"));
        assert_eq!(safe_extension_suffix("sample.exe").as_deref(), Some(".exe"));
        assert_eq!(
            safe_extension_suffix("clip.unknown").as_deref(),
            Some(".unknown")
        );
    }

    #[test]
    fn safe_extension_suffix_rejects_missing_or_unsafe_extensions() {
        assert_eq!(safe_extension_suffix("sample"), None);
        assert_eq!(safe_extension_suffix("sample."), None);
        // Longer than `MAX_PRESERVED_EXTENSION_LEN` (9 chars): rejected on
        // length, not on whether the format is recognized.
        assert_eq!(safe_extension_suffix("clip.123456789"), None);
        // Non-ASCII-alphanumeric characters are rejected even though
        // `Path::extension()` on a basename can never smuggle a path
        // separator through here.
        assert_eq!(safe_extension_suffix("clip.mp3;rm"), None);
    }

    #[test]
    fn safe_extension_suffix_uses_only_the_client_file_basename() {
        assert_eq!(
            safe_extension_suffix("..\\..\\nested\\sample.wav").as_deref(),
            Some(".wav")
        );
        assert_eq!(
            safe_extension_suffix("../../nested/sample.mp3").as_deref(),
            Some(".mp3")
        );
    }

    #[test]
    fn parse_bool_field_accepts_true_false_values() {
        assert!(parse_bool_field("diarize", "true").unwrap());
        assert!(parse_bool_field("diarize", "1").unwrap());
        assert!(!parse_bool_field("diarize", "false").unwrap());
        assert!(!parse_bool_field("diarize", "0").unwrap());
    }

    #[test]
    fn parse_bool_field_rejects_unknown_values() {
        let error = parse_bool_field("diarize", "yes").unwrap_err();

        match error {
            super::ApiError::BadRequest(message) => {
                assert!(message.contains("Unsupported boolean value 'yes'"));
                assert!(message.contains("diarize"));
            }
            other => panic!("expected BadRequest, got {other:?}"),
        }
    }

    // Disk-headroom checks below inject `available_bytes` directly (rather
    // than filling a real disk) per `check_disk_headroom_bytes`'s doc comment.

    #[test]
    fn disk_headroom_check_fails_closed_when_available_space_is_below_the_floor() {
        let error = check_disk_headroom_bytes(Some(1024)).unwrap_err();

        match error {
            super::ApiError::InsufficientDiskSpace(message) => {
                assert!(message.contains("Not enough free disk space"), "{message}");
                assert!(!message.contains("/tmp/openasr-upload-test"), "{message}");
            }
            other => panic!("expected InsufficientDiskSpace, got {other:?}"),
        }
    }

    #[test]
    fn disk_headroom_check_passes_when_available_space_is_ample() {
        assert!(check_disk_headroom_bytes(Some(64 * 1024 * 1024 * 1024)).is_ok());
    }

    #[test]
    fn disk_headroom_check_stays_permissive_when_probe_is_unsupported() {
        // `None` means the platform/probe couldn't tell -- must not block
        // uploads on that basis, matching pull.rs's `ensure_available_space`.
        assert!(check_disk_headroom_bytes(None).is_ok());
    }

    async fn response_json_body(response: Response) -> serde_json::Value {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read response body");
        serde_json::from_slice(&bytes).expect("response body is JSON")
    }

    /// Pins the id-scoped endpoint's default: an id with no published report
    /// yet (or already finished, or never registered) reads as idle, exactly
    /// like the legacy endpoint's no-run-active body -- never a 404, since
    /// "no signal yet" is a normal, expected part of a run's lifecycle (e.g.
    /// still resolving the model) that the client already treats as
    /// "fall back to a time estimate."
    #[tokio::test]
    async fn transcription_progress_by_id_defaults_to_idle_body_for_unknown_id() {
        let distribution = crate::DistributionContext::new(crate::DistributionRuntime {
            openasr_home: None,
            catalog_url: None,
            catalog_local_override: None,
        });
        let response = super::transcription_progress_by_id(
            AxumPath("transcription-progress-by-id-unknown-probe".to_string()),
            Extension(crate::ServerAuth::disabled()),
            Extension(distribution),
            HeaderMap::new(),
        )
        .await
        .expect("unknown id must not error");
        let value = response_json_body(response).await;
        assert_eq!(value["phase"], serde_json::Value::Null);
        assert_eq!(value["fraction"], serde_json::json!(0.0));
        assert_eq!(value["done"], serde_json::json!(0));
        assert_eq!(value["total"], serde_json::json!(0));
    }

    #[test]
    fn device_cannot_read_operator_local_progress() {
        assert!(
            !super::caller_may_control_transcription(None, Some("device-a"), false),
            "missing owner is operator-local; device tokens must see idle, not the live job"
        );
    }

    #[tokio::test]
    async fn transcription_progress_serializes_every_rich_stage_field() {
        use openasr_core::api::backend::{NativeTranscriptionProgress, TranscriptionStage};

        let response = axum::Json(super::TranscriptionProgressBody::from_progress(
            NativeTranscriptionProgress::new(
                TranscriptionStage::IdentifySpeakers,
                Some(0.4),
                0.625,
                Some(8),
                Some(20),
                Some("embedding speaker windows".to_string()),
            ),
        ))
        .into_response();
        let value = response_json_body(response).await;

        assert_eq!(value["phase"], serde_json::json!("decode"));
        assert_eq!(value["fraction"], serde_json::json!(0.625));
        assert_eq!(value["done"], serde_json::json!(625));
        assert_eq!(value["total"], serde_json::json!(1000));
        assert_eq!(value["stage"], serde_json::json!("identify_speakers"));
        assert_eq!(value["stage_fraction"], serde_json::json!(0.4));
        assert_eq!(value["completed_units"], serde_json::json!(8));
        assert_eq!(value["total_units"], serde_json::json!(20));
        assert_eq!(value["overall_fraction"], serde_json::json!(0.625));
        assert_eq!(value["indeterminate"], serde_json::json!(false));
        assert_eq!(
            value["detail"],
            serde_json::json!("embedding speaker windows")
        );
    }
}

// ── Error type ────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub(crate) enum TranscriptionRuntimeError {
    Backend(openasr_core::BackendError),
}

impl From<TranscriptionRuntimeError> for ApiError {
    fn from(error: TranscriptionRuntimeError) -> Self {
        match error {
            TranscriptionRuntimeError::Backend(error) => Self::Backend(error),
        }
    }
}
