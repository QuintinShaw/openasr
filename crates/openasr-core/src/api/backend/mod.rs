use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    str::FromStr,
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::arch::OpenAsrArchitectureRegistry;
use crate::models::language::LanguageMode;

mod mock;
mod native;
mod request_context;

pub use mock::transcribe_with_mock_backend;
pub use native::{
    GgmlAbortCallbackGuard, NativeBackend, NativeBackendBatch, NativeBackendExecutor,
    NativeRuntimeModelAdapter, NativeRuntimeModelIdSource, NativeRuntimeModelIdentity,
    NativeRuntimeModelIdentityError, NativeTranscriptionPhase, NativeTranscriptionProgress,
    ProgressBackendClass, ProgressPlan, ProgressPlanInput, ProgressReporter, ProgressSegmenterKind,
    RecordingRequirements, RequestAttemptId, RequestAttemptIdError, RequestExecutionContext,
    SliceBoundaryControl, TranscriptionControl, TranscriptionStage,
    align_plain_transcript_to_audio, describe_native_runtime_model_mismatch,
    duration_weighted_fraction, native_runtime_model_adapter_for_path,
    native_runtime_model_adapter_for_verified_pack, native_runtime_model_refs_match,
    native_runtime_realtime_capabilities_for_path,
    native_runtime_transcription_capabilities_for_path, native_transcription_progress_for_id,
    refine_existing_transcription_timeline, resolve_local_native_runtime_model_identity,
    validate_local_native_model_pack_path, verify_native_runtime_model_pack_path,
};
pub(crate) use native::{UnstableDecodeTextObserver, WorkProgressObserver};
pub(crate) use request_context::log_failure_context;
pub use request_context::{
    FailureCategory, FailureGpuMemoryContext, RequestSource, format_failure_context_line,
    format_request_context_line, log_request_context,
};

pub const NATIVE_RUNTIME_MODEL_ID_AUTO: &str = "__openasr_native_runtime_model_id_auto__";

// TS export for the `/v1/capabilities` HTTP wire contract (openasr-server's
// `CapabilitiesResponse` pulls this type in through
// `TranscriptionBackendCapabilities`): gated to `cfg(any(test, feature =
// "ts-export"))`. `test` covers this crate's own build; `ts-export` (see this
// crate's Cargo.toml) is what lets openasr-server's cross-crate golden test
// see the TS impl when this crate is compiled as its ordinary (non-test)
// library dependency -- `cfg(test)` alone cannot reach across a crate
// boundary. Either way ts-rs stays out of a normal shipped build: `ts-export`
// defaults off and only openasr-server's dev-dependency edge turns it on. See
// crates/openasr-server/src/http_wire_bindings_test.rs for the golden
// "regenerate == committed" guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/http-wire/")
)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Mock,
    Native,
}

impl BackendKind {
    pub const ALL: &'static [&'static str] = &["mock", "native"];
    pub const SELECTABLE: &'static [&'static str] = Self::ALL;
}

/// Public execution-target vocabulary. Coarse values (`auto` / `cpu` /
/// `accelerated`) stay the wire default; a physical GPU id from
/// `GET /v1/devices` pins one card and is fail-closed on miss.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub enum ExecutionTarget {
    #[default]
    Auto,
    Cpu,
    Accelerated,
    Device(String),
}

impl ExecutionTarget {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Accelerated => "accelerated",
            Self::Device(id) => id,
        }
    }

    /// Parse a public execution-target string. Coarse names stay reserved;
    /// any other valid device-id token is accepted here and resolved later
    /// against the live GPU list (unknown ids fail closed at resolve).
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "" => Err("execution_target must not be empty".to_string()),
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "accelerated" => Ok(Self::Accelerated),
            other => {
                if !is_public_device_id_token(other) {
                    return Err(format!(
                        "Unsupported execution_target '{other}'. Use auto, cpu, accelerated, \
                         or a physical GPU id from GET /v1/devices."
                    ));
                }
                Ok(Self::Device(other.to_string()))
            }
        }
    }
}

fn is_public_device_id_token(raw: &str) -> bool {
    !raw.is_empty()
        && raw.is_ascii()
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && byte != b'/' && byte != b'\\')
}

impl fmt::Display for ExecutionTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExecutionTarget {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value)
    }
}

impl Serialize for ExecutionTarget {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ExecutionTarget {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Speech task selected per request. `Transcribe` keeps the audio's source
/// language; `Translate` is the Whisper-native X->English speech-translation
/// task. Family-neutral on purpose: every family flows through the same option
/// plumbing, but only whisper acts on `Translate` (others reject it explicitly).
/// Default is `Transcribe` so an omitted task is byte-identical to today.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionTask {
    #[default]
    Transcribe,
    Translate,
}

impl TranscriptionTask {
    pub const ALL: &'static [&'static str] = &["transcribe", "translate"];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Translate => "translate",
        }
    }
}

impl fmt::Display for TranscriptionTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TranscriptionTask {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "transcribe" => Ok(Self::Transcribe),
            "translate" => Ok(Self::Translate),
            other => Err(format!(
                "Unsupported task '{other}'. Use one of: {}.",
                Self::ALL.join(", ")
            )),
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Mock => "mock",
            Self::Native => "native",
        })
    }
}

impl FromStr for BackendKind {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "mock" => Ok(Self::Mock),
            "native" => Ok(Self::Native),
            other => Err(format!(
                "Unsupported backend '{other}'. Use one of: {}.",
                Self::SELECTABLE.join(", ")
            )),
        }
    }
}

use crate::{LongFormOptions, PhraseBiasConfig};

// TS export for the realtime wire contract (crate::realtime pulls this type
// in through RealtimeBackendCapabilities) *and* the `/v1/capabilities` HTTP
// wire contract (openasr-server's `CapabilitiesResponse.realtime` pulls it in
// through the same `RealtimeBackendCapabilities`): gated to `cfg(any(test,
// feature = "ts-export"))`, see the `BackendKind` doc above for why the
// feature exists alongside `test`. See
// crates/openasr-core/src/realtime/wire_bindings_test.rs and
// crates/openasr-server/src/http_wire_bindings_test.rs for the two golden
// "regenerate == committed" guards this type participates in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/realtime-wire/")
)]
#[serde(rename_all = "snake_case")]
pub enum BackendCapabilityBehavior {
    Supported,
    RejectRequest,
    MetadataOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/realtime-wire/")
)]
pub struct BackendFeatureCapability {
    pub supported: bool,
    pub behavior: BackendCapabilityBehavior,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
}

impl BackendFeatureCapability {
    pub const fn supported() -> Self {
        Self {
            supported: true,
            behavior: BackendCapabilityBehavior::Supported,
            reason: None,
        }
    }

    pub const fn reject_request(reason: &'static str) -> Self {
        Self {
            supported: false,
            behavior: BackendCapabilityBehavior::RejectRequest,
            reason: Some(reason),
        }
    }

    pub const fn metadata_only(reason: &'static str) -> Self {
        Self {
            supported: false,
            behavior: BackendCapabilityBehavior::MetadataOnly,
            reason: Some(reason),
        }
    }
}

/// Per-pack source-language capability, derived from the resolved [`LanguageMode`].
/// Serialized into `/v1/capabilities` so clients present only the language
/// controls a given model actually honors. Drift-free by construction: it is
/// produced from the same mode the fail-closed gate dispatches on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/http-wire/")
)]
pub struct LanguageCapability {
    /// Stable machine tag: detect_and_specify | detect_implicit | specify_only |
    /// fixed_monolingual | fixed_multilingual.
    pub mode: &'static str,
    /// Whether omitting the language (auto) is honored. Always true.
    pub auto_supported: bool,
    /// Whether an explicit per-request language selection is honored.
    pub specify_supported: bool,
    /// The language used when none is requested (the conditioned default, or the
    /// intrinsically fixed single language).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_language: Option<&'static str>,
    /// Languages a fixed-multilingual model is built for (no per-request choice).
    /// Empty for the other modes.
    #[serde(skip_serializing_if = "<[&str]>::is_empty")]
    pub fixed_languages: &'static [&'static str],
    /// Why an explicit selection is rejected, when `specify_supported` is false
    /// for a reason worth surfacing (e.g. not implemented yet).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
}

impl From<LanguageMode> for LanguageCapability {
    fn from(mode: LanguageMode) -> Self {
        match mode {
            LanguageMode::DetectAndSpecify => Self {
                mode: "detect_and_specify",
                auto_supported: true,
                specify_supported: true,
                default_language: None,
                fixed_languages: &[],
                reason: None,
            },
            LanguageMode::DetectImplicit { reject_reason } => Self {
                mode: "detect_implicit",
                auto_supported: true,
                specify_supported: false,
                default_language: None,
                fixed_languages: &[],
                reason: Some(reject_reason),
            },
            LanguageMode::SpecifyOnly { default_language } => Self {
                mode: "specify_only",
                auto_supported: true,
                specify_supported: true,
                default_language: Some(default_language),
                fixed_languages: &[],
                reason: None,
            },
            LanguageMode::FixedMonolingual { language } => Self {
                mode: "fixed_monolingual",
                auto_supported: true,
                specify_supported: false,
                default_language: Some(language),
                fixed_languages: &[],
                reason: None,
            },
            LanguageMode::FixedMultilingual { languages } => Self {
                mode: "fixed_multilingual",
                auto_supported: true,
                specify_supported: false,
                default_language: None,
                fixed_languages: languages,
                reason: None,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/http-wire/")
)]
pub struct TranscriptionBackendCapabilities {
    pub backend: BackendKind,
    pub segment_timestamps: BackendFeatureCapability,
    pub word_timestamps: BackendFeatureCapability,
    pub diarization: BackendFeatureCapability,
    pub phrase_bias: BackendFeatureCapability,
    pub inference_threads: BackendFeatureCapability,
    pub language: LanguageCapability,
}

impl TranscriptionBackendCapabilities {
    pub fn for_backend_kind(backend: BackendKind) -> Self {
        let unsupported_diarization = BackendFeatureCapability::reject_request(
            "Diarization is not implemented for this backend; requests with diarize=true are rejected.",
        );
        let unsupported_phrase_bias = BackendFeatureCapability::reject_request(
            "Phrase bias / hotword boosting is not implemented for this backend; requests with phrase_bias or hotword fields are rejected.",
        );
        let inference_threads = BackendFeatureCapability::supported();
        // Backend-level default; the native path overrides this per pack in
        // `native_runtime_transcription_capabilities_for_path`.
        let language = LanguageCapability::from(LanguageMode::DetectAndSpecify);

        match backend {
            BackendKind::Mock => Self {
                backend,
                segment_timestamps: BackendFeatureCapability::supported(),
                word_timestamps: BackendFeatureCapability::supported(),
                diarization: unsupported_diarization,
                phrase_bias: unsupported_phrase_bias,
                inference_threads,
                language,
            },
            BackendKind::Native => Self {
                backend,
                segment_timestamps: BackendFeatureCapability::supported(),
                word_timestamps: BackendFeatureCapability::supported(),
                diarization: unsupported_diarization,
                phrase_bias: BackendFeatureCapability::supported(),
                inference_threads,
                language,
            },
        }
    }
}

/// Optional Rumble-2-Flash transcription controls. Explicit values, including
/// false, require a Rumble pack. An omitted field follows the upstream template.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RumbleOptions {
    /// Render numbers as digits (default true).
    pub digits: Option<bool>,
    /// Keep hesitation words (default false).
    pub filler: Option<bool>,
    /// Keep repeated words (default true).
    pub verbatim: Option<bool>,
}

/// Applies only to explicitly requested speaker vector exports, never to Voice ID matching.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerEmbeddingPolicy {
    #[default]
    Strict,
    BestEffort,
}

/// Where an offline transcription request's audio comes from.
///
/// [`Self::FileWithSamples`] keeps a real source file path for display and
/// diagnostics while decoding from already-prepared in-memory samples.
/// [`Self::Samples`] carries no path at all, so an in-memory request cannot
/// name a file the backend might try to open.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptionInput {
    /// Path to a real audio file; the backend reads and decodes it.
    File(std::path::PathBuf),
    /// Decoded 16 kHz mono f32 samples with no backing file.
    Samples(Arc<Vec<f32>>),
    /// A real audio file plus its already-decoded in-memory samples; the
    /// samples are the decode source and the path stays for display/logging.
    FileWithSamples {
        path: std::path::PathBuf,
        samples: Arc<Vec<f32>>,
    },
}

impl TranscriptionInput {
    pub fn file(path: impl Into<std::path::PathBuf>) -> Self {
        Self::File(path.into())
    }

    pub fn samples(samples: Arc<Vec<f32>>) -> Self {
        Self::Samples(samples)
    }

    /// The real file path, if this input names one.
    pub fn file_path(&self) -> Option<&std::path::Path> {
        match self {
            Self::File(path) | Self::FileWithSamples { path, .. } => Some(path),
            Self::Samples(_) => None,
        }
    }

    /// Already-decoded in-memory samples, if this input carries them.
    pub fn prepared_samples(&self) -> Option<&Arc<Vec<f32>>> {
        match self {
            Self::File(_) => None,
            Self::Samples(samples) | Self::FileWithSamples { samples, .. } => Some(samples),
        }
    }

    /// Attaches or replaces in-memory samples on this input.
    pub fn with_prepared_samples(self, prepared_samples: Option<Arc<Vec<f32>>>) -> Self {
        match (self, prepared_samples) {
            (Self::File(path), Some(samples)) => Self::FileWithSamples { path, samples },
            (Self::File(path), None) => Self::File(path),
            (Self::Samples(_), Some(samples)) => Self::Samples(samples),
            (Self::Samples(samples), None) => Self::Samples(samples),
            (Self::FileWithSamples { path, .. }, Some(samples)) => {
                Self::FileWithSamples { path, samples }
            }
            (Self::FileWithSamples { path, .. }, None) => Self::File(path),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptionRequest {
    pub input: TranscriptionInput,
    pub model_id: String,
    pub model_pack_path: Option<std::path::PathBuf>,
    pub language: Option<String>,
    pub task: Option<TranscriptionTask>,
    pub prompt: Option<String>,
    pub rumble: RumbleOptions,
    pub phrase_bias: Option<PhraseBiasConfig>,
    pub inference_threads: Option<u16>,
    pub execution_target: Option<ExecutionTarget>,
    /// Legacy field kept for source compatibility. It no longer affects decoding
    /// or the server’s per-model admission limit.
    pub serve_batch_max_native_sessions: Option<usize>,
    pub word_timestamps: bool,
    /// Opt-in refinement tier (`--word-timestamps=aligned` / API
    /// `word_timestamps_mode=aligned`): after the family's own decode produces
    /// the transcript and its approximate per-word timestamps, re-run the
    /// installed Qwen3-ForcedAligner-0.6B capability pack over the finished
    /// text and full audio and replace each segment's words with the
    /// aligner-refined spans. Requires `word_timestamps` to also be `true`
    /// (checked fail-closed, not silently implied) and the capability pack to
    /// already be installed -- the native backend never downloads it.
    pub word_timestamps_refine: bool,
    /// Request-layer timeline precision policy (Auto / Always / Off). See
    /// [`crate::subtitle::TimelinePrecisionPolicy`].
    pub timeline_precision: crate::subtitle::TimelinePrecisionPolicy,
    /// True when the response will need subtitle-grade timed cues (CLI/server
    /// SRT or VTT). Auto policy uses this to decide whether native anchors must
    /// be validated and, if unreliable, whole-document forced alignment.
    pub needs_subtitle_export: bool,
    pub longform: Option<LongFormOptions>,
    pub display_file_name: Option<String>,
    /// The single user-facing Voice ID switch: "tell me who is speaking".
    ///
    /// One user intent, deliberately not one mechanism. Which speaker
    /// segmentation source runs is decided from the resolved model's
    /// `arch::SpeakerSegmentationSource` (in-decoder markup vs the external
    /// pipeline, including opt-in Nemotron). Both sources converge on the
    /// same acoustic evidence, unknown rejection, cross-scope stitching,
    /// and enrolled-person matcher, so an explicit request fails closed when
    /// that embedder is unavailable.
    pub voice_id: bool,
    /// Anonymous speaker separation without enrolled-person matching.
    /// Remote compute uses this so `diarize=true` does not open Voice ID.
    pub anonymous_diarize: bool,
    /// Opt-in per-speaker embeddings on `verbose_json`. Requires diarization
    /// (Voice ID or anonymous diarize) and an external diarizer. Nemotron
    /// uses bounded clean speech windows to produce the requested vectors.
    /// In-decoder families fail closed because they have no centroids.
    pub return_speaker_embeddings: bool,
    pub speaker_embedding_policy: SpeakerEmbeddingPolicy,
    /// Recording-level segmenter preference. Local callers may override the
    /// host default. Remote device requests inherit the host policy.
    #[doc(hidden)]
    pub voice_id_segmenter: crate::config::VoiceIdSegmenterPreference,
    /// Persisted speaker-embedder preference. Default remains ReDimNet2.
    #[doc(hidden)]
    pub voice_id_embedder: crate::config::VoiceIdEmbedderPreference,
    /// Exact speaker count to force during diarization clustering (the
    /// `DiarizeHint::NumSpeakers` hint), in
    /// `1..=crate::diarize::contract::MAX_DIARIZATION_SPEAKERS`; `None` lets
    /// the automatic strategy decide. The native request boundary rejects an
    /// out-of-range value instead of silently clamping it.
    pub diarize_speakers: Option<u8>,
    /// Whether the punctuation-restoration post-processing stage may run.
    /// Defaults to `true` (auto-on): the stage itself is separately gated on
    /// the resolved model's `emits_punctuation` capability being `Some(false)`
    /// and on the FireRedPunc capability pack actually being installed, so
    /// this flag is only a user-facing opt-out (the desktop punctuation
    /// preference toggle), not the primary gate. Never triggers a download --
    /// same fail-closed contract as `word_timestamps_refine`.
    pub punctuate: bool,
    /// Which call path built this request (CLI transcribe/live, server
    /// transcribe/translate/realtime). Besides diagnostics, this enforces
    /// request-shape policy such as file-only recording Voice ID; real entry
    /// points must therefore set it via [`Self::with_source`]. Defaults to
    /// [`RequestSource::Unspecified`] for legacy embedded callers and tests.
    pub source: RequestSource,
    /// The *source* audio's real sample rate/channel count (before this
    /// crate's normalization pipeline resamples/downmixes to 16 kHz mono) --
    /// diagnostics only, logged verbatim into the `stage=request_context`
    /// line. `None` when the caller has no source format to report (a
    /// synthesized-format realtime utterance request sets these explicitly to
    /// its true captured format instead of leaving them `None`; a file
    /// request sets them from [`crate::audio::AudioInputInfo`] once
    /// `prepare_audio_input` has probed/decoded the file). Never a
    /// normalization-pipeline constant -- see
    /// [`crate::api::backend::request_context`]'s honesty contract.
    pub source_sample_rate_hz: Option<u32>,
    pub source_channels: Option<u16>,
    /// The *source* file's container/codec extension (e.g. `"m4a"`,
    /// `"mp3"`), lowercased, with no leading dot -- before any conversion
    /// this pipeline performs to reach the normalized WAV it actually
    /// decodes. Same honesty contract as `source_sample_rate_hz`: `None` when
    /// genuinely unknown, never guessed, and never the *file name* or any
    /// other path component -- extension only.
    pub source_container: Option<String>,
    /// Cancel/pause/resume control and request id for this decode, carried
    /// explicitly rather than through the (removed) thread-local
    /// transcription control -- see [`crate::RequestExecutionContext`].
    /// Defaults to an uncancellable context in [`Self::new`]; the server
    /// sets a real one via [`Self::with_execution_context`] when the client
    /// registered a transcription id.
    pub execution_context: Arc<crate::RequestExecutionContext>,
}

impl TranscriptionRequest {
    pub fn new(input_path: impl Into<std::path::PathBuf>, model_id: impl Into<String>) -> Self {
        Self {
            input: TranscriptionInput::file(input_path),
            model_id: model_id.into(),
            model_pack_path: None,
            language: None,
            task: None,
            prompt: None,
            rumble: RumbleOptions::default(),
            phrase_bias: None,
            inference_threads: None,
            execution_target: None,
            serve_batch_max_native_sessions: None,
            word_timestamps: false,
            word_timestamps_refine: false,
            timeline_precision: crate::subtitle::TimelinePrecisionPolicy::Auto,
            needs_subtitle_export: false,
            longform: None,
            display_file_name: None,
            voice_id: false,
            anonymous_diarize: false,
            return_speaker_embeddings: false,
            speaker_embedding_policy: SpeakerEmbeddingPolicy::Strict,
            voice_id_segmenter: crate::config::VoiceIdSegmenterPreference::Auto,
            voice_id_embedder: crate::config::VoiceIdEmbedderPreference::ReDimNet2,
            diarize_speakers: None,
            punctuate: true,
            source: RequestSource::default(),
            source_sample_rate_hz: None,
            source_channels: None,
            source_container: None,
            execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                "TranscriptionRequest::new()'s pre-opt-in default; a caller needing \
                 cancellation attaches a real context via with_execution_context",
            )),
        }
    }

    /// Attach a measured device preference without changing the requested
    /// target or taking ownership of another request's cancellation control.
    pub fn with_file_preference(
        mut self,
        preference: Option<Arc<crate::device::execution_policy::FileExecutionPreference>>,
    ) -> Self {
        Arc::make_mut(&mut self.execution_context).file_preference = preference;
        self
    }

    /// Attaches the explicit cancel/pause/resume context for this request.
    /// Callers with nothing to cancel (CLI single-shot transcribe) can leave
    /// [`Self::new`]'s uncancellable default in place.
    pub fn with_execution_context(
        mut self,
        execution_context: Arc<crate::RequestExecutionContext>,
    ) -> Self {
        self.execution_context = execution_context;
        self
    }

    /// Attaches in-memory samples so the native backend can skip re-reading
    /// a file from disk -- see [`TranscriptionInput`].
    pub fn with_prepared_samples(mut self, prepared_samples: Option<Arc<Vec<f32>>>) -> Self {
        self.input = self.input.with_prepared_samples(prepared_samples);
        self
    }

    pub fn with_source(mut self, source: RequestSource) -> Self {
        self.source = source;
        self
    }

    /// Sets the source audio's real sample rate/channel count for the
    /// `stage=request_context` log line. Pass `None` for either when it is
    /// genuinely unknown -- never a normalization constant; see this field's
    /// doc comment.
    pub fn with_source_audio_format(
        mut self,
        sample_rate_hz: Option<u32>,
        channels: Option<u16>,
    ) -> Self {
        self.source_sample_rate_hz = sample_rate_hz;
        self.source_channels = channels;
        self
    }

    /// Sets the source file's container/codec extension for the
    /// `stage=request_context` log line. Pass the raw extension (e.g.
    /// `"m4a"`) or `None` when genuinely unknown -- never the file name; see
    /// this field's doc comment.
    pub fn with_source_container(mut self, container: Option<String>) -> Self {
        self.source_container = container;
        self
    }

    pub fn with_language(mut self, language: Option<String>) -> Self {
        self.language = language;
        self
    }

    pub fn with_task(mut self, task: Option<TranscriptionTask>) -> Self {
        self.task = task;
        self
    }

    pub fn with_rumble(mut self, controls: RumbleOptions) -> Self {
        self.rumble = controls;
        self
    }

    pub fn with_prompt(mut self, prompt: Option<String>) -> Self {
        self.prompt = prompt;
        self
    }

    pub fn with_phrase_bias(mut self, phrase_bias: Option<PhraseBiasConfig>) -> Self {
        self.phrase_bias = phrase_bias;
        self
    }

    /// Sets the native GGML CPU thread budget for this request, ahead of
    /// `OPENASR_GGML_CPU_THREADS`. `None` uses the environment or workload
    /// defaults. This does not cap process-wide concurrency.
    pub fn with_inference_threads(mut self, inference_threads: Option<u16>) -> Self {
        self.inference_threads = inference_threads;
        self
    }

    pub fn with_execution_target(mut self, execution_target: Option<ExecutionTarget>) -> Self {
        self.execution_target = execution_target;
        self
    }

    pub fn with_serve_batch_max_native_sessions(
        mut self,
        max_native_sessions: Option<usize>,
    ) -> Self {
        self.serve_batch_max_native_sessions = max_native_sessions;
        self
    }

    pub fn with_word_timestamps(mut self, word_timestamps: bool) -> Self {
        self.word_timestamps = word_timestamps;
        self
    }

    pub fn with_word_timestamps_refine(mut self, word_timestamps_refine: bool) -> Self {
        self.word_timestamps_refine = word_timestamps_refine;
        self
    }

    pub fn with_timeline_precision(
        mut self,
        timeline_precision: crate::subtitle::TimelinePrecisionPolicy,
    ) -> Self {
        self.timeline_precision = timeline_precision;
        self
    }

    pub fn with_needs_subtitle_export(mut self, needs_subtitle_export: bool) -> Self {
        self.needs_subtitle_export = needs_subtitle_export;
        self
    }

    pub fn with_longform(mut self, longform: Option<LongFormOptions>) -> Self {
        self.longform = longform;
        self
    }

    pub fn with_model_pack_path(mut self, model_pack_path: Option<std::path::PathBuf>) -> Self {
        self.model_pack_path = model_pack_path;
        self
    }

    pub fn with_display_file_name(mut self, display_file_name: Option<String>) -> Self {
        self.display_file_name = display_file_name;
        self
    }

    pub fn with_voice_id(mut self, voice_id: bool) -> Self {
        self.voice_id = voice_id;
        self
    }

    pub fn with_voice_id_segmenter(
        mut self,
        preference: crate::config::VoiceIdSegmenterPreference,
    ) -> Self {
        self.voice_id_segmenter = preference;
        self
    }

    pub fn with_voice_id_embedder(
        mut self,
        preference: crate::config::VoiceIdEmbedderPreference,
    ) -> Self {
        self.voice_id_embedder = preference;
        self
    }

    pub fn with_anonymous_diarize(mut self, anonymous_diarize: bool) -> Self {
        self.anonymous_diarize = anonymous_diarize;
        self
    }

    pub fn with_speaker_embedding_policy(mut self, policy: SpeakerEmbeddingPolicy) -> Self {
        self.speaker_embedding_policy = policy;
        self
    }

    pub fn with_return_speaker_embeddings(mut self, return_speaker_embeddings: bool) -> Self {
        self.return_speaker_embeddings = return_speaker_embeddings;
        self
    }

    pub fn with_diarize_speakers(mut self, diarize_speakers: Option<u8>) -> Self {
        self.diarize_speakers = diarize_speakers;
        self
    }

    pub fn with_punctuation(mut self, punctuate: bool) -> Self {
        self.punctuate = punctuate;
        self
    }
}

// Serde shape is byte-for-byte the API's `JsonSegment`/`JsonWord` (see
// `format/json.rs`): same field order, same `skip_serializing_if`. This is what
// lets daemon history persist `segments_json` and hand it back to the desktop
// export UI without a second, drifting segment schema. `#[serde(default)]` on
// every skippable field makes the round-trip robust when those fields were
// omitted on write.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f32,
    pub end: f32,
    /// Mean softmax probability of the decoded tokens forming this word
    /// (`0..=1`), when the family's decoder exposes per-token scores; `None`
    /// otherwise — never invented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_person_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_snapshot_label: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<WordTimestamp>,
}

impl Segment {
    fn whole_clip(text: &str, duration: f32, words: Vec<WordTimestamp>) -> Self {
        Self {
            start: 0.0,
            end: duration,
            text: text.to_owned(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words,
        }
    }

    /// A decoded word timeline needs both a transcript and timed words.
    pub(crate) fn from_timed_words(
        text: &str,
        duration: f32,
        words: Vec<WordTimestamp>,
    ) -> Vec<Self> {
        if words.is_empty() || text.is_empty() {
            Vec::new()
        } else {
            vec![Self::whole_clip(text, duration, words)]
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionLongFormMetadata {
    pub chunk_count: usize,
    pub skipped_silent_chunks: usize,
    pub duplicate_merge_count: usize,
    pub provenance: Vec<String>,
}

/// Why a decode stopped before it had described all the audio it was given.
///
/// Both values mean the same thing to a consumer -- the transcript is short --
/// but they are not the same defect, and collapsing them hides which one
/// happened. A guard trip is a model/quantization failure on this audio; an
/// exhausted budget is a configuration shortfall. Only the second is fixable by
/// raising a limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeTruncationReason {
    /// The shared degenerate-repeat guard ended the decode and dropped the
    /// looping tail. Everything after the point the loop started was never
    /// transcribed.
    DegenerateRepeatGuard,
    /// The generation budget ran out before the model emitted a stop token.
    /// The family kept the generated prefix instead of failing the request.
    BudgetExhausted,
}

impl DecodeTruncationReason {
    /// Stable machine-readable tag, used in the serialized transcript and in
    /// the longform provenance strings so both channels name the same thing.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DegenerateRepeatGuard => "degenerate-repeat-guard",
            Self::BudgetExhausted => "budget-exhausted",
        }
    }
}

/// One decode that stopped short of its own audio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeTruncation {
    pub reason: DecodeTruncationReason,
    /// Point, in this decode's own seconds (relative to the buffer handed to
    /// the executor), up to which the transcript still describes the audio.
    ///
    /// `None` is the honest answer for a family that emits no intra-decode
    /// timestamps: its transcript is one span over the whole buffer, so the
    /// only number available is the buffer length -- which would read as
    /// "nothing was lost" and is exactly the claim a truncated decode cannot
    /// make. Presence of the truncation is the load-bearing signal; the
    /// anchor is an extra a timestamped family can supply.
    pub transcript_covers_up_to_seconds: Option<f32>,
}

/// Absolute range of the original recording supplied to one decode.
///
/// This identifies the input window for a truncated decode after any longform
/// packing has been mapped back to the source recording. It is deliberately
/// not an assertion about the exact portion omitted by the model: a decode
/// without an intra-decode anchor cannot honestly identify that boundary, and
/// overlapping windows do not mean another decode recovered its transcript.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeSourceAudioRange {
    pub start_seconds: f32,
    pub end_seconds: f32,
}

/// A truncated decode as seen from the finished transcript, tagged with which
/// decode unit produced it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruncatedDecode {
    /// 1-based longform slice index; `None` when the whole request decoded in
    /// a single pass.
    pub slice_index: Option<usize>,
    pub truncation: DecodeTruncation,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Transcription {
    pub text: String,
    /// Manuscript reading paragraphs. New results are speaker-merged; legacy
    /// rows may hold either reading paragraphs or pre-0.1.31 cue-sized
    /// segments (when `subtitle_cues` is empty, SRT/VTT falls back here).
    pub segments: Vec<Segment>,
    /// Short subtitle cues for SRT/VTT and on-screen display. Empty on legacy
    /// data and on paths that have not run the dual-view projection yet.
    pub subtitle_cues: Vec<Segment>,
    /// Provenance of the word timeline. `None` on legacy data.
    pub timeline_quality: Option<crate::subtitle::TimelineQuality>,
    /// Why a requested precise timeline was not used. Present when in-process
    /// alignment gates failed and the native approximate timeline was kept.
    pub timeline_degraded_reason: Option<String>,
    pub longform: Option<TranscriptionLongFormMetadata>,
    /// Language the transcription is in (e.g. `en`). For whisper this is the
    /// auto-detected language (or the explicit `--language`); `None` for families
    /// that do not report a language.
    pub language: Option<String>,
    /// Decodes behind this transcript that stopped before describing all of
    /// their audio. Empty is the normal case and means every decode ended on
    /// its own stop token.
    ///
    /// This lives on the transcript rather than on the long-form metadata
    /// because it is a property of the text itself, and because long-form
    /// metadata is absent exactly where truncation is easiest to hit
    /// unnoticed: a short recording that decodes in a single pass.
    pub truncated_decodes: Vec<TruncatedDecode>,
    /// Speakers this transcript labels anonymously, with why Voice ID did not
    /// put a name on them (see
    /// `crate::diarize::voice_id::naming`). Empty when Voice ID was off, when
    /// nothing was diarized, or when every speaker was named.
    ///
    /// Refusing to name is normal and deliberate; refusing *invisibly* is the
    /// defect this field exists to close. A caller rendering `SPEAKER_01` with
    /// no explanation cannot tell "too short to judge" from "not enrolled"
    /// from "the speaker model is missing", and users read all three as the
    /// feature being broken.
    pub unnamed_speakers: Vec<crate::diarize::voice_id::UnnamedSpeaker>,
    /// Per-speaker embeddings copied from external diarization centroids.
    /// Present only when the caller opted in; omitted from the default
    /// transcript and from every non-`verbose_json` renderer.
    pub speaker_embeddings: Option<SpeakerEmbeddingPayload>,
}

/// How vectors in [`SpeakerEmbeddingSpace`] are normalized. Production
/// centroids are already L2; the JSON field is the comparability contract,
/// not a request to re-normalize.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/http-wire/")
)]
pub enum SpeakerEmbeddingNormalization {
    #[serde(rename = "l2")]
    L2,
}

/// Comparability metadata for per-speaker embedding vectors. Pack fingerprint
/// plus dimension plus L2 is the space identity; this is not Voice ID's
/// `EmbeddingSpace` (no matcher policy).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[cfg_attr(any(test, feature = "ts-export"), derive(ts_rs::TS))]
#[cfg_attr(
    any(test, feature = "ts-export"),
    ts(export_to = "generated/http-wire/")
)]
pub struct SpeakerEmbeddingSpace {
    pub model_id: String,
    pub pack_fingerprint: String,
    pub dim: usize,
    pub normalization: SpeakerEmbeddingNormalization,
}

/// Internal transcript payload: space plus `SPEAKER_NN` -> vector. JSON
/// rendering splits this into a WhisperX/Speakr label map plus a sibling
/// `speaker_embedding_space` object.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerEmbeddingPayload {
    pub space: SpeakerEmbeddingSpace,
    pub vectors: BTreeMap<String, Vec<f32>>,
    /// Recording-local labels and machine-readable reasons, only for best-effort exports.
    pub omitted: BTreeMap<String, &'static str>,
}

impl SpeakerEmbeddingPayload {
    /// Copy already-computed clustering centroids. Empty centroids or a
    /// missing embedder identity yield `Ok(None)` rather than inventing a
    /// space. A dimension mismatch fails closed instead of truncating.
    pub fn from_timeline(
        timeline: &crate::diarize::contract::SpeakerTimeline,
        embedder: &dyn crate::diarize::embed::SpeakerEmbedder,
    ) -> Result<Option<Self>, BackendError> {
        if timeline.centroids.is_empty() || embedder.identity().is_none() {
            return Ok(None);
        }
        Self::export(timeline, embedder, SpeakerEmbeddingPolicy::Strict).map(Some)
    }

    fn export(
        timeline: &crate::diarize::contract::SpeakerTimeline,
        embedder: &dyn crate::diarize::embed::SpeakerEmbedder,
        policy: SpeakerEmbeddingPolicy,
    ) -> Result<Self, BackendError> {
        let identity = embedder
            .identity()
            .ok_or_else(|| BackendError::NativeFailClosed {
                reason: "Speaker embedding identity unavailable.".into(),
            })?;
        let expected_dim = identity.embedding_dim;
        if embedder.embedding_dim() != expected_dim {
            return Err(speaker_embedding_dimension_mismatch(
                expected_dim,
                embedder.embedding_dim(),
            ));
        }
        let mut vectors = BTreeMap::new();
        for (speaker_id, embedding) in &timeline.centroids {
            if embedding.dim() != expected_dim {
                return Err(speaker_embedding_dimension_mismatch(
                    expected_dim,
                    embedding.dim(),
                ));
            }
            let norm = embedding
                .0
                .iter()
                .map(|component| component * component)
                .sum::<f32>()
                .sqrt();
            if !norm.is_finite() || (norm - 1.0).abs() > 1e-3 {
                return Err(BackendError::NativeFailClosed {
                    reason: format!(
                        "Speaker embedding L2 norm {norm} is outside 1.0 ± 0.001; refusing to claim l2 normalization."
                    ),
                });
            }
            vectors.insert(speaker_id.label(), embedding.0.clone());
        }
        let mut omitted = BTreeMap::new();
        for turn in &timeline.turns {
            let label = turn.speaker.label();
            if !vectors.contains_key(&label) {
                if policy == SpeakerEmbeddingPolicy::Strict {
                    return Err(BackendError::NativeFailClosed {
                        reason: format!("insufficient clean speech to export a vector for {label}"),
                    });
                }
                omitted.insert(label, "insufficient_clean_speech");
            }
        }
        Ok(Self {
            omitted,
            space: SpeakerEmbeddingSpace {
                model_id: identity.catalog_model_id,
                pack_fingerprint: identity.pack_fingerprint,
                dim: expected_dim,
                normalization: SpeakerEmbeddingNormalization::L2,
            },
            vectors,
        })
    }
}

fn speaker_embedding_dimension_mismatch(expected: usize, actual: usize) -> BackendError {
    BackendError::NativeFailClosed {
        reason: format!(
            "Speaker embedding dimension mismatch: expected {expected}, got {actual}. The request was rejected instead of truncating vectors."
        ),
    }
}

impl Transcription {
    /// Wrap a nonempty text in a single clip-length segment. Keep the
    /// language on empty decodes and never synthesize word timings.
    pub(crate) fn segment_if_nonempty(
        text: String,
        duration: f32,
        words: Vec<WordTimestamp>,
        language: Option<String>,
    ) -> Self {
        if text.is_empty() {
            return Self {
                text,
                language,
                ..Self::default()
            };
        }
        Self::single_segment(text, duration, words, language)
    }

    /// Emit a single clip-length segment even when the decoder produced no text.
    pub(crate) fn single_segment(
        text: String,
        duration: f32,
        words: Vec<WordTimestamp>,
        language: Option<String>,
    ) -> Self {
        Self {
            segments: vec![Segment::whole_clip(&text, duration, words)],
            text,
            language,
            ..Self::default()
        }
    }

    /// Whether any decode behind this transcript stopped short of its audio.
    pub fn is_truncated(&self) -> bool {
        !self.truncated_decodes.is_empty()
    }

    /// Original-recording windows supplied to truncated native decodes.
    ///
    /// Native records these in longform provenance instead of extending
    /// [`TruncatedDecode`], which callers construct as a public struct literal.
    /// Only the native `input=[<f32>s,<f32>s)` spelling is accepted. Rust's
    /// shortest f32 display representation round-trips through this parser;
    /// malformed, non-finite, negative, reversed, and conflicting records are
    /// deliberately omitted rather than guessed.
    pub fn truncated_source_audio_ranges(&self) -> BTreeMap<Option<usize>, DecodeSourceAudioRange> {
        const PREFIX: &str = "core.native.decode.truncated:slices=";
        let mut ranges = BTreeMap::new();
        let mut conflicts = BTreeSet::new();
        let Some(metadata) = self.longform.as_ref() else {
            return ranges;
        };
        for provenance in &metadata.provenance {
            let Some(entries) = provenance.strip_prefix(PREFIX) else {
                continue;
            };
            for entry in entries.split(';') {
                let Some((slice, range)) = parse_truncated_source_audio_range(entry) else {
                    continue;
                };
                if conflicts.contains(&slice) {
                    continue;
                }
                match ranges.get(&slice) {
                    Some(existing) if existing != &range => {
                        ranges.remove(&slice);
                        conflicts.insert(slice);
                    }
                    Some(_) => {}
                    None => {
                        ranges.insert(slice, range);
                    }
                }
            }
        }
        ranges
    }
}

fn parse_truncated_source_audio_range(
    entry: &str,
) -> Option<(Option<usize>, DecodeSourceAudioRange)> {
    let (scope, remainder) = entry.split_once('@')?;
    let slice = if scope == "single-pass" {
        None
    } else {
        Some(scope.parse::<usize>().ok().filter(|index| *index > 0)?)
    };
    let (_, encoded_range) = remainder.rsplit_once(":input=[")?;
    let encoded_range = encoded_range.strip_suffix(')')?;
    let (start_seconds, end_seconds) = encoded_range.split_once("s,")?;
    let end_seconds = end_seconds.strip_suffix('s')?;
    let start_seconds = start_seconds.parse::<f32>().ok()?;
    let end_seconds = end_seconds.parse::<f32>().ok()?;
    if !start_seconds.is_finite()
        || !end_seconds.is_finite()
        || start_seconds < 0.0
        || end_seconds < 0.0
        || start_seconds >= end_seconds
    {
        return None;
    }
    Some((
        slice,
        DecodeSourceAudioRange {
            start_seconds,
            end_seconds,
        },
    ))
}

pub fn add_segment_word_timestamps(transcription: &mut Transcription) {
    for segment in &mut transcription.segments {
        if !segment.words.is_empty() {
            continue;
        }
        segment.words = derive_segment_word_timestamps(segment);
    }
}

fn derive_segment_word_timestamps(segment: &Segment) -> Vec<WordTimestamp> {
    let words = segment.text.split_whitespace().collect::<Vec<_>>();
    if words.is_empty() {
        return Vec::new();
    }
    let duration = (segment.end - segment.start).max(0.0);
    if duration == 0.0 {
        return words
            .into_iter()
            .map(|word| WordTimestamp {
                word: word.to_string(),
                start: segment.start,
                end: segment.start,
                confidence: None,
            })
            .collect();
    }

    let total_chars = words
        .iter()
        .map(|word| word.chars().count().max(1))
        .sum::<usize>() as f32;
    let mut cursor = segment.start;
    words
        .iter()
        .enumerate()
        .map(|(index, word)| {
            let start = cursor;
            let end = if index + 1 == words.len() {
                segment.end
            } else {
                cursor + duration * (word.chars().count().max(1) as f32 / total_chars)
            };
            cursor = end;
            WordTimestamp {
                word: (*word).to_string(),
                start,
                end,
                confidence: None,
            }
        })
        .collect()
}

pub trait TranscriptionBackend {
    fn transcribe(&self, request: TranscriptionRequest) -> Result<Transcription, BackendError>;
}

pub(crate) fn reject_unsupported_diarization(
    request: &TranscriptionRequest,
    backend: &'static str,
) -> Result<(), BackendError> {
    if request.voice_id
        || (request.anonymous_diarize
            && request.voice_id_segmenter == crate::config::VoiceIdSegmenterPreference::Nemotron)
    {
        return Err(BackendError::DiarizationNotSupported { backend });
    }

    Ok(())
}

pub(crate) fn reject_unsupported_phrase_bias(
    request: &TranscriptionRequest,
    backend: &'static str,
) -> Result<(), BackendError> {
    if request
        .phrase_bias
        .as_ref()
        .is_some_and(|phrase_bias| !phrase_bias.is_empty())
    {
        return Err(BackendError::PhraseBiasNotSupported { backend });
    }

    Ok(())
}

pub(crate) fn reject_unsupported_phrase_bias_for_model(
    adapter: &'static str,
    model_family: &'static str,
    supported: bool,
    phrase_bias: Option<&PhraseBiasConfig>,
) -> Result<(), BackendError> {
    if supported || phrase_bias.is_none_or(PhraseBiasConfig::is_empty) {
        return Ok(());
    }

    Err(BackendError::PhraseBiasUnsupportedByModel {
        adapter: adapter.to_string(),
        model_family: model_family.to_string(),
    })
}

/// True when this native family honors a non-English source-language decode
/// hint (multilingual Whisper, Cohere transcribe). The realtime server uses
/// this to decide whether the session-level translation source declaration
/// (`session.language="zh"`) may also be forwarded to the ASR session as a
/// decode hint; families that fail closed on hints they ignore must not
/// receive it.
pub fn native_adapter_supports_source_language_hint(adapter_id: &str) -> bool {
    OpenAsrArchitectureRegistry::with_builtins()
        .find_by_adapter_id(adapter_id)
        .is_some_and(|descriptor| descriptor.execution_contract.supports_source_language_hint)
}

/// Post-family-selection fail-closed gate: reject `task=translate` on a family
/// that cannot translate, or an explicit source language the resolved
/// [`LanguageMode`] cannot honor, naming the actual adapter. The default request
/// (`Transcribe` + unset/auto language) never trips this, so the WER-0 golden
/// path is untouched.
pub(crate) fn reject_unsupported_task_or_language(
    adapter_id: &'static str,
    language_mode: LanguageMode,
    task: TranscriptionTask,
    language: Option<&str>,
) -> Result<(), BackendError> {
    let supports_translation_task = OpenAsrArchitectureRegistry::with_builtins()
        .find_by_adapter_id(adapter_id)
        .is_some_and(|descriptor| descriptor.execution_contract.supports_translation_task);
    if task == TranscriptionTask::Translate && !supports_translation_task {
        return Err(BackendError::RequestOptionUnsupportedByModel {
            adapter: adapter_id,
            option: "task=translate",
            reason: "Speech translation is only available on multilingual Whisper packs.",
        });
    }
    reject_unsupported_language(adapter_id, language_mode, language)
}

/// Fail-closed gate for an explicit source language, dispatched on the resolved
/// per-pack [`LanguageMode`]. An unset/empty (auto) language never trips it, so
/// the default decode path stays byte-identical.
pub(crate) fn reject_unsupported_language(
    adapter_id: &'static str,
    language_mode: LanguageMode,
    language: Option<&str>,
) -> Result<(), BackendError> {
    let requested = match language.map(str::trim) {
        None => return Ok(()),
        Some("") => return Ok(()),
        Some(language) => language,
    };
    match language_mode {
        // Explicit code accepted here; the family prompt builder validates that
        // the concrete `<|code|>` token exists and fails closed otherwise.
        LanguageMode::DetectAndSpecify | LanguageMode::SpecifyOnly { .. } => Ok(()),
        LanguageMode::DetectImplicit { reject_reason } => {
            Err(BackendError::RequestOptionUnsupportedByModel {
                adapter: adapter_id,
                option: "language",
                reason: reject_reason,
            })
        }
        LanguageMode::FixedMonolingual { language: fixed } => {
            if requested.eq_ignore_ascii_case(fixed) {
                Ok(())
            } else {
                Err(BackendError::RequestOptionUnsupportedByModel {
                    adapter: adapter_id,
                    option: "language",
                    reason: "This model transcribes a single fixed language and cannot be set to another.",
                })
            }
        }
        LanguageMode::FixedMultilingual { .. } => {
            Err(BackendError::RequestOptionUnsupportedByModel {
                adapter: adapter_id,
                option: "language",
                reason: "This model transcribes its built-in language set and does not accept a per-request language selection.",
            })
        }
    }
}

#[derive(Debug, Error)]
pub enum BackendError {
    #[error(
        "Voice ID is available only for file transcription, not realtime source '{request_source}'.\nTurn Voice ID off for Live/Dictation/realtime requests."
    )]
    VoiceIdUnsupportedForRealtime { request_source: &'static str },
    #[error(
        "Voice ID is not available for the {backend} backend in this setup.\nInstall the ReDimNet2-B6 speaker-embedder pack (redimnet2-b6-cn). Models without native speaker tracks also need an active local speaker segmenter (pyannote-segmentation-3.0, or an installed optional provider selected by the global policy); otherwise omit --diarize / diarize=true."
    )]
    DiarizationNotSupported { backend: &'static str },
    #[error(
        "External Voice ID needs an active local speaker segmenter pack. Install pyannote-segmentation-3.0 or an optional supported provider, or turn off Voice ID."
    )]
    DiarizationSegmenterUnavailable,
    #[error("External Voice ID failed closed: {reason}")]
    ExternalDiarizationFailed { reason: String },
    #[error(transparent)]
    VoiceIdIdentityFailed(#[from] crate::diarize::voice_id::SpeakerIdentityError),
    #[error(
        "The speakers hint requires diarize=true.\nThe request was rejected instead of silently ignoring speakers."
    )]
    DiarizeSpeakersRequiresDiarization,
    #[error(
        "return_speaker_embeddings requires diarize=true.\nThe request was rejected instead of silently ignoring return_speaker_embeddings."
    )]
    SpeakerEmbeddingsRequireDiarization,
    #[error(
        "Phrase bias / hotword boosting is not supported by the {backend} backend yet.\nThe request was rejected instead of silently ignoring phrase_bias."
    )]
    PhraseBiasNotSupported { backend: &'static str },
    #[error(
        "Phrase bias / hotword boosting is not supported by the '{model_family}' native model family ({adapter}).\nThe request was rejected instead of silently ignoring phrase_bias."
    )]
    PhraseBiasUnsupportedByModel {
        adapter: String,
        model_family: String,
    },
    #[error(
        "The '{adapter}' model does not support the requested {option}.\n{reason}\nThe request was rejected instead of silently ignoring the option."
    )]
    RequestOptionUnsupportedByModel {
        adapter: &'static str,
        option: &'static str,
        reason: &'static str,
    },
    #[error(
        "Native ASR Core backend requires an explicit local runtime pack path.\nCurrent status: native stays fail-closed without a caller-provided runtime pack.\nRun with --backend native --model-pack /absolute/or/relative/path/to/model.oasr, or use an installed model reference.\nRaw .gguf paths, remote URLs, and implicit downloads are not allowed."
    )]
    NativeModelPackPathRequired,
    #[error(
        "Native ASR Core local runtime source path was rejected: {reason}\nNative execution is local-path-only and fail-closed (no remote URLs, no implicit downloads)."
    )]
    NativeModelPackPathRejected { reason: String },
    // Kept for compatibility with existing server/API error mapping while the
    // native graph execution path is still fail-closed.
    #[error(
        "Native ASR Core input format is unsupported for local inference: {reason}\nProvide 16 kHz mono PCM WAV input (or normalize before backend dispatch)."
    )]
    NativeUnsupportedInputFormat { reason: String },
    #[error(
        "Native ASR Core requested model '{requested}' does not match local runtime source model id '{local}'.\nUse the local runtime model id or omit the model override."
    )]
    NativeModelSelectionMismatch { requested: String, local: String },
    #[error(
        "Native ASR Core transcription stayed fail-closed after local runtime source validation/dispatch: {reason}\nNo partial transcript was emitted."
    )]
    NativeFailClosed { reason: String },
    #[error("Native ASR execution device was not found: {detail}")]
    ExecutionDeviceNotFound { detail: String },
    #[error("Native ASR execution device is not exactly addressable: {detail}")]
    ExecutionDeviceNotAddressable { detail: String },
    #[error("Native ASR execution device failed to initialize: {detail}")]
    ExecutionDeviceInitFailed { detail: String },
    #[error(
        "Native ASR Core serve-batch decode is temporarily unavailable: {reason}\nThis is a transient condition; retry the request."
    )]
    ServeBatchUnavailable { reason: String, retryable: bool },
    #[error(
        "Native ASR Core transcription was canceled before completion.\nThe already-decoded portion was discarded; no partial transcript is returned."
    )]
    TranscriptionCanceled,
    #[error(
        "word_timestamps_refine=true (--word-timestamps=aligned) requires word_timestamps=true.\nThe request was rejected instead of silently aligning without emitting words."
    )]
    WordTimestampAlignmentRequiresWordTimestamps,
    #[error(
        "Forced alignment is not available for the {backend} backend: the Qwen3-ForcedAligner-0.6B capability pack is not installed.\nInstall it with `openasr pull qwen3-forced-aligner-0.6b`. Transcription can still use --word-timestamps for the model's own approximate timestamps."
    )]
    WordTimestampAlignmentPackMissing { backend: &'static str },
    #[error(
        "Forced alignment failed: {reason}\nThe request was rejected instead of returning a fabricated timeline."
    )]
    WordTimestampAlignmentFailed { reason: String },
    #[error(
        "Native ASR Core rejected this request before building its decode graph: this host does not have enough memory for it.\n{reason}"
    )]
    NativeInsufficientHostMemory { reason: String },
}

impl BackendError {
    const NO_ACCELERATOR: &str =
        "execution_target=accelerated was requested, but no ggml GPU device is available.";

    /// Preserve the legacy fail-closed variant for an explicit accelerated
    /// request. Other refusals, including verification errors, are distinct.
    pub fn is_device_unavailable(&self) -> bool {
        match self {
            Self::ExecutionDeviceNotFound { .. }
            | Self::ExecutionDeviceNotAddressable { .. }
            | Self::ExecutionDeviceInitFailed { .. } => true,
            Self::NativeFailClosed { reason } => reason == Self::NO_ACCELERATOR,
            _ => false,
        }
    }

    /// Map a typed execution-route failure onto the public backend error surface.
    ///
    /// Used by request-time route resolve and by dispatch recovery when a family
    /// executor stringified a graph-init `ExecutionRoute` error.
    pub fn from_execution_route_error(
        error: crate::device::execution_route::ExecutionRouteError,
    ) -> Self {
        use crate::device::execution_route::ExecutionRouteError;
        match error {
            ExecutionRouteError::DeviceNotFound { detail } => {
                Self::ExecutionDeviceNotFound { detail }
            }
            ExecutionRouteError::NotAddressable { detail } => {
                Self::ExecutionDeviceNotAddressable { detail }
            }
            ExecutionRouteError::InitFailed { detail } => {
                Self::ExecutionDeviceInitFailed { detail }
            }
            ExecutionRouteError::AcceleratedUnavailable => Self::NativeFailClosed {
                reason: Self::NO_ACCELERATOR.to_owned(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timed_words_require_text_and_anchors_without_trimming_either() {
        let words = vec![WordTimestamp {
            word: " 声".into(),
            start: 0.15,
            end: 0.5,
            confidence: None,
        }];
        assert!(Segment::from_timed_words("声", 1.5, Vec::new()).is_empty());
        assert!(Segment::from_timed_words("", 1.5, words.clone()).is_empty());
        let segments = Segment::from_timed_words(" ", 1.5, words.clone());
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, " ");
        assert_eq!(segments[0].words, words);
        assert_eq!((segments[0].start, segments[0].end), (0.0, 1.5));
    }

    #[test]
    fn single_segment_retains_an_empty_clip_and_the_supplied_end_time() {
        let output = Transcription::single_segment(String::new(), -1.5, Vec::new(), None);
        assert!(output.text.is_empty());
        assert_eq!(output.segments.len(), 1);
        let segment = &output.segments[0];
        assert!(segment.text.is_empty());
        assert!(segment.words.is_empty());
        assert_eq!((segment.start, segment.end), (0.0, -1.5));
    }

    #[test]
    fn nonempty_segment_uses_exact_text_and_preserves_supplied_metadata() {
        let words = vec![WordTimestamp {
            word: "声".into(),
            start: 0.1,
            end: 0.4,
            confidence: Some(0.75),
        }];
        let empty = Transcription::segment_if_nonempty(
            String::new(),
            1.25,
            words.clone(),
            Some("zh".into()),
        );
        assert_eq!(
            empty,
            Transcription {
                language: Some("zh".into()),
                ..Default::default()
            }
        );
        for text in ["  ", " 声 "] {
            let output =
                Transcription::segment_if_nonempty(text.to_owned(), 1.25, words.clone(), None);
            assert_eq!(output.text, text);
            assert_eq!(output.segments.len(), 1);
            let segment = &output.segments[0];
            assert_eq!(segment.text, text);
            assert_eq!((segment.start, segment.end), (0.0, 1.25));
            assert_eq!(segment.words, words);
            assert!(segment.speaker.is_none());
            assert!(output.language.is_none());
            assert!(output.subtitle_cues.is_empty());
        }
    }

    fn transcription_with_truncation_provenance(provenance: Vec<&str>) -> Transcription {
        Transcription {
            longform: Some(TranscriptionLongFormMetadata {
                chunk_count: 1,
                skipped_silent_chunks: 0,
                duplicate_merge_count: 0,
                provenance: provenance.into_iter().map(str::to_owned).collect(),
            }),
            ..Default::default()
        }
    }

    #[test]
    fn truncated_source_ranges_parse_lossless_native_provenance() {
        let start = 20.125_f32;
        let end = 40.375_f32;
        let transcription = transcription_with_truncation_provenance(vec![&format!(
            "core.native.decode.truncated:slices=3@?:budget-exhausted:input=[{start}s,{end}s);single-pass@?:degenerate-repeat-guard:input=[0s,1s)"
        )]);
        let ranges = transcription.truncated_source_audio_ranges();
        assert_eq!(ranges[&Some(3)].start_seconds.to_bits(), start.to_bits());
        assert_eq!(ranges[&Some(3)].end_seconds.to_bits(), end.to_bits());
        assert_eq!(ranges[&None].start_seconds, 0.0);
        assert_eq!(ranges[&None].end_seconds, 1.0);
    }

    #[test]
    fn truncated_source_ranges_reject_unknown_invalid_and_conflicting_records() {
        let transcription = transcription_with_truncation_provenance(vec![
            "unrelated:data",
            "core.native.decode.truncated:slices=0@?:budget-exhausted:input=[0s,1s);1@?:budget-exhausted:input=[-1s,1s);2@?:budget-exhausted:input=[NaNs,1s);3@?:budget-exhausted:input=[2s,1s);4@?:budget-exhausted:input=[0s,1s);5@?:budget-exhausted:input=[1s,1s)",
            "core.native.decode.truncated:slices=4@?:budget-exhausted:input=[0s,2s)",
        ]);
        assert!(transcription.truncated_source_audio_ranges().is_empty());
    }

    #[test]
    fn truncated_source_ranges_allow_repeated_identical_provenance() {
        let transcription = transcription_with_truncation_provenance(vec![
            "core.native.decode.truncated:slices=2@?:budget-exhausted:input=[1s,2s)",
            "core.native.decode.truncated:slices=2@?:budget-exhausted:input=[1s,2s)",
        ]);
        assert_eq!(
            transcription.truncated_source_audio_ranges(),
            BTreeMap::from([(
                Some(2),
                DecodeSourceAudioRange {
                    start_seconds: 1.0,
                    end_seconds: 2.0,
                },
            )])
        );
    }

    #[test]
    fn backend_kind_parser_accepts_mock() {
        assert_eq!("mock".parse(), Ok(BackendKind::Mock));
    }

    #[test]
    fn backend_kind_parser_accepts_native() {
        assert_eq!("native".parse(), Ok(BackendKind::Native));
    }

    #[test]
    fn backend_kind_parser_rejects_unknown_backend() {
        let error = "not-a-backend".parse::<BackendKind>().unwrap_err();
        assert!(error.contains("Unsupported backend 'not-a-backend'"));
        assert!(error.contains("mock, native"));
    }

    #[test]
    fn from_execution_route_error_preserves_typed_variants() {
        use crate::device::execution_route::ExecutionRouteError;

        assert!(matches!(
            BackendError::from_execution_route_error(ExecutionRouteError::device_not_found("cuda0")),
            BackendError::ExecutionDeviceNotFound { detail } if detail == "cuda0"
        ));
        assert!(matches!(
            BackendError::from_execution_route_error(ExecutionRouteError::not_addressable("metal")),
            BackendError::ExecutionDeviceNotAddressable { detail } if detail == "metal"
        ));
        assert!(matches!(
            BackendError::from_execution_route_error(ExecutionRouteError::init_failed("hip0")),
            BackendError::ExecutionDeviceInitFailed { detail } if detail == "hip0"
        ));
        assert!(matches!(
            BackendError::from_execution_route_error(ExecutionRouteError::AcceleratedUnavailable),
            BackendError::NativeFailClosed { reason }
                if reason.contains("execution_target=accelerated")
        ));
    }

    #[test]
    fn transcription_task_defaults_to_transcribe() {
        assert_eq!(TranscriptionTask::default(), TranscriptionTask::Transcribe);
        assert_eq!(TranscriptionTask::default().as_str(), "transcribe");
    }

    #[test]
    fn transcription_task_parser_accepts_both_tasks_case_insensitively() {
        assert_eq!("transcribe".parse(), Ok(TranscriptionTask::Transcribe));
        assert_eq!("translate".parse(), Ok(TranscriptionTask::Translate));
        assert_eq!("  Translate ".parse(), Ok(TranscriptionTask::Translate));
    }

    #[test]
    fn transcription_task_parser_rejects_unknown_task() {
        let error = "summarize".parse::<TranscriptionTask>().unwrap_err();
        assert!(error.contains("Unsupported task 'summarize'"));
        assert!(error.contains("transcribe, translate"));
    }

    #[test]
    fn execution_target_parses_coarse_and_physical_ids() {
        assert_eq!(
            ExecutionTarget::parse("auto").unwrap(),
            ExecutionTarget::Auto
        );
        assert_eq!(ExecutionTarget::parse("cpu").unwrap(), ExecutionTarget::Cpu);
        assert_eq!(
            ExecutionTarget::parse("accelerated").unwrap(),
            ExecutionTarget::Accelerated
        );
        assert_eq!(
            ExecutionTarget::parse("vulkan:amd-radeon-rx-7900-xtx").unwrap(),
            ExecutionTarget::Device("vulkan:amd-radeon-rx-7900-xtx".to_string())
        );
        assert!(ExecutionTarget::parse("not a device").is_err());
        assert!(ExecutionTarget::parse("").is_err());
        assert_eq!(
            serde_json::to_string(&ExecutionTarget::Device(
                "vulkan:amd-radeon-rx-7900-xtx".to_string()
            ))
            .unwrap(),
            "\"vulkan:amd-radeon-rx-7900-xtx\""
        );
        assert_eq!(
            serde_json::from_str::<ExecutionTarget>("\"cpu\"").unwrap(),
            ExecutionTarget::Cpu
        );
    }

    #[test]
    fn transcription_task_serde_roundtrips_snake_case() {
        assert_eq!(
            serde_json::to_string(&TranscriptionTask::Translate).unwrap(),
            "\"translate\""
        );
        assert_eq!(
            serde_json::from_str::<TranscriptionTask>("\"transcribe\"").unwrap(),
            TranscriptionTask::Transcribe
        );
    }

    #[test]
    fn auto_language_never_trips_gate_for_any_mode() {
        use crate::arch::WHISPER_GGML_ADAPTER_ID;
        let modes = [
            LanguageMode::DetectAndSpecify,
            LanguageMode::DetectImplicit { reject_reason: "x" },
            LanguageMode::SpecifyOnly {
                default_language: "en",
            },
            LanguageMode::FixedMonolingual { language: "en" },
            LanguageMode::FixedMultilingual {
                languages: &["en", "zh"],
            },
        ];
        // The unset/empty/auto sentinel must never trip the gate on any mode -
        // this is the byte-identical golden-path invariant.
        for mode in modes {
            for language in [None, Some(""), Some("   ")] {
                assert!(
                    reject_unsupported_task_or_language(
                        WHISPER_GGML_ADAPTER_ID,
                        mode,
                        TranscriptionTask::Transcribe,
                        language,
                    )
                    .is_ok(),
                    "auto/unset language must never trip the gate (mode {mode:?}, language {language:?})"
                );
            }
        }
    }

    #[test]
    fn source_language_hint_capability_matches_language_gate() {
        use crate::arch::{
            COHERE_TRANSCRIBE_GGML_ADAPTER_ID, QWEN3_ASR_GGML_ADAPTER_ID, WHISPER_GGML_ADAPTER_ID,
            XASR_ZIPFORMER_GGML_ADAPTER_ID,
        };
        // The realtime server uses this helper to decide whether the
        // translation source declaration may double as an ASR decode hint.
        assert!(native_adapter_supports_source_language_hint(
            WHISPER_GGML_ADAPTER_ID
        ));
        assert!(native_adapter_supports_source_language_hint(
            COHERE_TRANSCRIBE_GGML_ADAPTER_ID
        ));
        assert!(!native_adapter_supports_source_language_hint(
            XASR_ZIPFORMER_GGML_ADAPTER_ID
        ));
        assert!(!native_adapter_supports_source_language_hint(
            QWEN3_ASR_GGML_ADAPTER_ID
        ));
        assert!(!native_adapter_supports_source_language_hint(
            "unknown-adapter"
        ));
    }

    #[test]
    fn language_gate_matrix_matches_decision_table() {
        use crate::arch::{
            COHERE_TRANSCRIBE_GGML_ADAPTER_ID, MOONSHINE_GGML_ADAPTER_ID, WHISPER_GGML_ADAPTER_ID,
            XASR_ZIPFORMER_GGML_ADAPTER_ID,
        };
        let lang_ok = |adapter: &'static str, mode: LanguageMode, language: Option<&str>| {
            reject_unsupported_task_or_language(
                adapter,
                mode,
                TranscriptionTask::Transcribe,
                language,
            )
            .is_ok()
        };
        let lang_err = |adapter: &'static str, mode: LanguageMode, language: Option<&str>| {
            matches!(
                reject_unsupported_task_or_language(
                    adapter,
                    mode,
                    TranscriptionTask::Transcribe,
                    language,
                ),
                Err(BackendError::RequestOptionUnsupportedByModel {
                    option: "language",
                    ..
                })
            )
        };

        // DetectAndSpecify (multilingual whisper): any explicit code accepted at
        // the gate; the prompt builder validates the concrete token.
        assert!(lang_ok(
            WHISPER_GGML_ADAPTER_ID,
            LanguageMode::DetectAndSpecify,
            Some("fr")
        ));
        assert!(lang_ok(
            WHISPER_GGML_ADAPTER_ID,
            LanguageMode::DetectAndSpecify,
            Some("en")
        ));

        // SpecifyOnly (cohere): explicit code accepted at the gate.
        assert!(lang_ok(
            COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
            LanguageMode::SpecifyOnly {
                default_language: "en"
            },
            Some("fr")
        ));

        // DetectImplicit (qwen): every explicit hint rejected, including en.
        let qwen = LanguageMode::DetectImplicit {
            reject_reason: "language-conditioned prompting is not implemented yet",
        };
        assert!(lang_err(WHISPER_GGML_ADAPTER_ID, qwen, Some("fr")));
        assert!(lang_err(WHISPER_GGML_ADAPTER_ID, qwen, Some("en")));

        // FixedMonolingual{en} (moonshine, whisper.en): only en accepted.
        let mono = LanguageMode::FixedMonolingual { language: "en" };
        assert!(lang_ok(MOONSHINE_GGML_ADAPTER_ID, mono, Some("en")));
        assert!(lang_ok(MOONSHINE_GGML_ADAPTER_ID, mono, Some("EN")));
        assert!(lang_err(MOONSHINE_GGML_ADAPTER_ID, mono, Some("fr")));

        // FixedMultilingual (xasr): every explicit hint rejected, even set members.
        let xasr = LanguageMode::FixedMultilingual {
            languages: &["en", "zh"],
        };
        assert!(lang_err(XASR_ZIPFORMER_GGML_ADAPTER_ID, xasr, Some("en")));
        assert!(lang_err(XASR_ZIPFORMER_GGML_ADAPTER_ID, xasr, Some("zh")));
        assert!(lang_err(XASR_ZIPFORMER_GGML_ADAPTER_ID, xasr, Some("fr")));
    }

    #[test]
    fn translate_gate_is_whisper_only() {
        use crate::arch::{COHERE_TRANSCRIBE_GGML_ADAPTER_ID, WHISPER_GGML_ADAPTER_ID};
        // Whisper honors translate.
        assert!(
            reject_unsupported_task_or_language(
                WHISPER_GGML_ADAPTER_ID,
                LanguageMode::DetectAndSpecify,
                TranscriptionTask::Translate,
                Some("fr"),
            )
            .is_ok()
        );
        // Cohere takes a source language but cannot translate.
        assert!(matches!(
            reject_unsupported_task_or_language(
                COHERE_TRANSCRIBE_GGML_ADAPTER_ID,
                LanguageMode::SpecifyOnly {
                    default_language: "en"
                },
                TranscriptionTask::Translate,
                None,
            ),
            Err(BackendError::RequestOptionUnsupportedByModel {
                option: "task=translate",
                ..
            })
        ));
        // Unknown adapters fail closed because capability lookup has no
        // descriptor to authorize the task.
        assert!(matches!(
            reject_unsupported_task_or_language(
                "unknown-adapter",
                LanguageMode::DetectAndSpecify,
                TranscriptionTask::Translate,
                None,
            ),
            Err(BackendError::RequestOptionUnsupportedByModel {
                option: "task=translate",
                ..
            })
        ));
    }

    #[test]
    fn language_capability_does_not_drift_from_gate() {
        // The advertised capability is produced from the same mode the gate
        // dispatches on, so the two must never disagree.
        let modes = [
            LanguageMode::DetectAndSpecify,
            LanguageMode::DetectImplicit {
                reject_reason: "nope",
            },
            LanguageMode::SpecifyOnly {
                default_language: "en",
            },
            LanguageMode::FixedMonolingual { language: "en" },
            LanguageMode::FixedMultilingual {
                languages: &["en", "zh"],
            },
        ];
        let adapter = "test-adapter";
        for mode in modes {
            let cap = LanguageCapability::from(mode);
            // Auto is always honored and never trips the gate.
            assert!(cap.auto_supported);
            assert!(reject_unsupported_language(adapter, mode, None).is_ok());

            if cap.specify_supported {
                assert!(
                    reject_unsupported_language(adapter, mode, Some("fr")).is_ok(),
                    "{}: advertised specify_supported but gate rejected a code",
                    cap.mode
                );
            } else {
                assert!(
                    reject_unsupported_language(adapter, mode, Some("fr")).is_err(),
                    "{}: not specify_supported but gate accepted a foreign code",
                    cap.mode
                );
            }

            // The advertised default must itself pass the gate.
            if let Some(default) = cap.default_language {
                assert!(
                    reject_unsupported_language(adapter, mode, Some(default)).is_ok(),
                    "{}: advertised default '{default}' rejected by gate",
                    cap.mode
                );
            }
        }
    }

    #[test]
    fn current_backend_capabilities_expose_unsupported_options() {
        for backend in [BackendKind::Mock, BackendKind::Native] {
            let capabilities = TranscriptionBackendCapabilities::for_backend_kind(backend);
            assert_eq!(capabilities.backend, backend);
            assert!(capabilities.segment_timestamps.supported);
            assert!(capabilities.word_timestamps.supported);
            assert_eq!(
                capabilities.word_timestamps.behavior,
                BackendCapabilityBehavior::Supported
            );
            assert!(!capabilities.diarization.supported);
            assert_eq!(
                capabilities.phrase_bias.supported,
                backend == BackendKind::Native
            );
            assert!(capabilities.inference_threads.supported);
            assert_eq!(
                capabilities.inference_threads.behavior,
                BackendCapabilityBehavior::Supported
            );
        }
    }

    #[test]
    fn segment_word_timestamps_are_distributed_within_segment_bounds() {
        let mut transcription = Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: "hello world".to_string(),
            segments: vec![Segment {
                start: 1.0,
                end: 3.0,
                text: "hello world".to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            longform: None,
            language: None,
            ..Default::default()
        };

        add_segment_word_timestamps(&mut transcription);

        assert_eq!(transcription.segments[0].words.len(), 2);
        assert_eq!(transcription.segments[0].words[0].word, "hello");
        assert_eq!(transcription.segments[0].words[0].start, 1.0);
        assert!(transcription.segments[0].words[0].end <= 3.0);
        assert_eq!(transcription.segments[0].words[1].word, "world");
        assert_eq!(transcription.segments[0].words[1].end, 3.0);
    }

    struct IdentifiedEmbedder {
        dim: usize,
        fingerprint: &'static str,
    }

    impl crate::diarize::embed::SpeakerEmbedder for IdentifiedEmbedder {
        fn embed(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
        ) -> Result<crate::diarize::contract::SpeakerEmbedding, crate::diarize::embed::EmbedError>
        {
            Ok(crate::diarize::contract::SpeakerEmbedding::l2_normalized(
                vec![1.0; self.dim],
            ))
        }

        fn embedding_dim(&self) -> usize {
            self.dim
        }

        fn identity(&self) -> Option<crate::diarize::embed::SpeakerEmbedderIdentity> {
            Some(
                crate::diarize::embed::SpeakerEmbedderIdentity::unlabeled_fixture(
                    crate::diarize::embed::SpeakerEmbedderFamily::ReDimNet2,
                    self.dim,
                    self.fingerprint,
                ),
            )
        }
    }

    struct IdentitylessEmbedder;

    impl crate::diarize::embed::SpeakerEmbedder for IdentitylessEmbedder {
        fn embed(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
        ) -> Result<crate::diarize::contract::SpeakerEmbedding, crate::diarize::embed::EmbedError>
        {
            Ok(crate::diarize::contract::SpeakerEmbedding::l2_normalized(
                vec![1.0, 0.0],
            ))
        }

        fn embedding_dim(&self) -> usize {
            2
        }
    }

    fn centroid_timeline(
        vectors: Vec<(u32, Vec<f32>)>,
    ) -> crate::diarize::contract::SpeakerTimeline {
        crate::diarize::contract::SpeakerTimeline {
            turns: Vec::new(),
            centroids: vectors
                .into_iter()
                .map(|(id, values)| {
                    (
                        crate::diarize::contract::SpeakerId(id),
                        crate::diarize::contract::SpeakerEmbedding(values),
                    )
                })
                .collect(),
        }
    }

    #[test]
    fn speaker_embedding_payload_from_timeline_copies_l2_centroids() {
        let timeline = centroid_timeline(vec![(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])]);
        let embedder = IdentifiedEmbedder {
            dim: 2,
            fingerprint: "sha256:test-pack",
        };
        let payload = SpeakerEmbeddingPayload::from_timeline(&timeline, &embedder)
            .expect("matching dims")
            .expect("centroids present");
        assert_eq!(payload.space.model_id, "unknown");
        assert_eq!(payload.space.pack_fingerprint, "sha256:test-pack");
        assert_eq!(payload.space.dim, 2);
        assert_eq!(
            payload.space.normalization,
            SpeakerEmbeddingNormalization::L2
        );
        assert_eq!(payload.vectors["SPEAKER_00"], vec![1.0, 0.0]);
        assert_eq!(payload.vectors["SPEAKER_01"], vec![0.0, 1.0]);
    }

    #[test]
    fn speaker_embedding_payload_from_timeline_omits_empty_or_identityless() {
        let embedder = IdentifiedEmbedder {
            dim: 2,
            fingerprint: "sha256:test-pack",
        };
        assert!(
            SpeakerEmbeddingPayload::from_timeline(
                &crate::diarize::contract::SpeakerTimeline::default(),
                &embedder
            )
            .unwrap()
            .is_none()
        );
        let timeline = centroid_timeline(vec![(0, vec![1.0, 0.0])]);
        assert!(
            SpeakerEmbeddingPayload::from_timeline(&timeline, &IdentitylessEmbedder)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn speaker_embedding_payload_from_timeline_rejects_dimension_mismatch() {
        let embedder = IdentifiedEmbedder {
            dim: 2,
            fingerprint: "sha256:test-pack",
        };
        let timeline = centroid_timeline(vec![(0, vec![1.0, 0.0, 0.0])]);
        let error = SpeakerEmbeddingPayload::from_timeline(&timeline, &embedder)
            .expect_err("mismatched centroid dim must fail closed");
        assert!(
            matches!(error, BackendError::NativeFailClosed { reason } if reason.contains("dimension mismatch"))
        );
    }

    /// Promise: `speaker_embedding_space.normalization: "l2"` describes the
    /// vectors actually returned on verbose_json, not a label stamped onto raw
    /// centroids.
    ///
    /// If correct: copied centroids in the rendered body have L2 ≈ 1, and the
    /// copy path refuses to claim `"l2"` for anything else instead of silently
    /// re-normalizing. Otherwise Y: JSON says `"l2"` while `SPEAKER_00` is an
    /// unnormalized `[3, 4]`.
    #[test]
    fn rt_379_speaker_embedding_space_l2_matches_vectors() {
        let embedder = IdentifiedEmbedder {
            dim: 2,
            fingerprint: "sha256:test-pack",
        };

        let unnormalized = centroid_timeline(vec![(0, vec![3.0, 4.0])]);
        let error = SpeakerEmbeddingPayload::from_timeline(&unnormalized, &embedder)
            .expect_err("a non-unit centroid must not be published under an l2 claim");
        assert!(
            matches!(&error, BackendError::NativeFailClosed { reason } if reason.contains("l2")),
            "unexpected error: {error:?}"
        );

        let timeline = centroid_timeline(vec![(0, vec![0.6, 0.8])]);
        let payload = SpeakerEmbeddingPayload::from_timeline(&timeline, &embedder)
            .expect("matching dims")
            .expect("centroids present");
        let transcription = Transcription {
            text: "hello".to_string(),
            speaker_embeddings: Some(payload),
            ..Default::default()
        };
        let rendered =
            crate::render_transcription(&transcription, crate::ResponseFormat::VerboseJson)
                .expect("verbose_json should render");
        let parsed: serde_json::Value = serde_json::from_str(&rendered).expect("json");
        assert_eq!(
            parsed["speaker_embedding_space"]["normalization"], "l2",
            "wire contract claims l2: {rendered}"
        );
        let vector = parsed["speaker_embeddings"]["SPEAKER_00"]
            .as_array()
            .unwrap_or_else(|| panic!("missing SPEAKER_00 vector: {rendered}"));
        assert_eq!(
            vector.len(),
            parsed["speaker_embedding_space"]["dim"]
                .as_u64()
                .expect("dim") as usize,
            "space.dim must match vector length: {rendered}"
        );
        let norm = vector
            .iter()
            .map(|value| {
                let x = value.as_f64().expect("f32 component") as f32;
                x * x
            })
            .sum::<f32>()
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "verbose_json claimed l2 but SPEAKER_00 has L2={norm}: {rendered}"
        );
    }
}
