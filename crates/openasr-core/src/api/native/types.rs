use std::{fmt, path::PathBuf, sync::Arc};

use crate::realtime::RealtimeSessionId;
use crate::{LongFormOptions, PhraseBiasConfig, RequestSource, TranscriptionTask};

use super::errors::NativeAsrError;

macro_rules! impl_enum_str_display {
    ($name:ident { $($variant:ident => $value:literal),+ $(,)? }) => {
        impl $name {
            pub fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $value,)+
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAsrCapabilityClass {
    Unsupported,
    NativeModelAdapter,
    FilePerUtteranceFallback,
}

impl_enum_str_display!(NativeAsrCapabilityClass {
    Unsupported => "unsupported",
    NativeModelAdapter => "native-model-adapter",
    FilePerUtteranceFallback => "file-per-utterance-fallback",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAsrBenchmarkStatus {
    NotBenchmarked,
    BenchmarkRequired,
    Benchmarked,
}

impl_enum_str_display!(NativeAsrBenchmarkStatus {
    NotBenchmarked => "not-benchmarked",
    BenchmarkRequired => "benchmark-required",
    Benchmarked => "benchmarked",
});

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAsrCapabilities {
    pub class: NativeAsrCapabilityClass,
    pub supports_true_streaming: bool,
    pub supports_partials: bool,
    /// True only when the true-streaming session uses the frame-sync
    /// append-only partial driver (fixed low-latency chunks, never revises
    /// already-emitted text). False for buffered/windowed re-decode
    /// streaming, even though that also reports `supports_partials`.
    pub supports_frame_sync_partials: bool,
    pub supports_timestamps: bool,
    /// Whether the model's own decode carries speaker structure
    /// (`arch::SpeakerSegmentationSource::InDecoder`). NOT "speakers are
    /// available for this request": an `External`-segmentation family gets
    /// speakers from the installed VAD + speaker-embedder path instead, which
    /// is a live host fact rather than a model fact and is therefore resolved
    /// at the reporting site, not cached here.
    pub supports_in_decoder_speakers: bool,
    pub supports_phrase_bias: bool,
    pub supports_quantized_models: bool,
    pub supports_hardware_acceleration: bool,
    pub benchmark_status: NativeAsrBenchmarkStatus,
}

impl NativeAsrCapabilities {
    const fn baseline(
        class: NativeAsrCapabilityClass,
        benchmark_status: NativeAsrBenchmarkStatus,
        supports_true_streaming: bool,
    ) -> Self {
        Self {
            class,
            supports_true_streaming,
            supports_partials: false,
            supports_frame_sync_partials: false,
            supports_timestamps: false,
            supports_in_decoder_speakers: false,
            supports_phrase_bias: false,
            supports_quantized_models: false,
            supports_hardware_acceleration: false,
            benchmark_status,
        }
    }

    pub const fn unsupported() -> Self {
        Self::baseline(
            NativeAsrCapabilityClass::Unsupported,
            NativeAsrBenchmarkStatus::NotBenchmarked,
            false,
        )
    }

    pub const fn file_per_utterance_fallback() -> Self {
        Self::baseline(
            NativeAsrCapabilityClass::FilePerUtteranceFallback,
            NativeAsrBenchmarkStatus::NotBenchmarked,
            false,
        )
    }

    pub const fn native_offline() -> Self {
        Self::baseline(
            NativeAsrCapabilityClass::NativeModelAdapter,
            NativeAsrBenchmarkStatus::BenchmarkRequired,
            false,
        )
    }

    pub const fn native_true_streaming() -> Self {
        Self::baseline(
            NativeAsrCapabilityClass::NativeModelAdapter,
            NativeAsrBenchmarkStatus::BenchmarkRequired,
            true,
        )
    }

    pub const fn with_partial_results(mut self, supported: bool) -> Self {
        self.supports_partials = supported;
        self
    }

    pub const fn with_frame_sync_partials(mut self, supported: bool) -> Self {
        self.supports_frame_sync_partials = supported;
        self
    }

    pub const fn with_timestamps(mut self, supported: bool) -> Self {
        self.supports_timestamps = supported;
        self
    }

    pub const fn with_in_decoder_speakers(mut self, supported: bool) -> Self {
        self.supports_in_decoder_speakers = supported;
        self
    }

    pub const fn with_phrase_bias(mut self, supported: bool) -> Self {
        self.supports_phrase_bias = supported;
        self
    }

    pub const fn with_quantized_models(mut self, supported: bool) -> Self {
        self.supports_quantized_models = supported;
        self
    }

    pub const fn with_hardware_acceleration(mut self, supported: bool) -> Self {
        self.supports_hardware_acceleration = supported;
        self
    }

    pub const fn with_benchmark_status(mut self, status: NativeAsrBenchmarkStatus) -> Self {
        self.benchmark_status = status;
        self
    }

    pub fn is_native_adapter(&self) -> bool {
        self.class == NativeAsrCapabilityClass::NativeModelAdapter
    }
}

#[derive(Clone)]
enum NativeAsrModelPackProof {
    Verified(Arc<crate::models::pack_verifier::VerifiedPack>),
    #[cfg(test)]
    UnverifiedFixture,
}

#[derive(Clone)]
pub struct NativeAsrModelPackRef {
    pub id: String,
    pub family: String,
    pub variant: Option<String>,
    pub root: PathBuf,
    pub manifest_path: Option<PathBuf>,
    proof: NativeAsrModelPackProof,
}

impl fmt::Debug for NativeAsrModelPackRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeAsrModelPackRef")
            .field("id", &self.id)
            .field("family", &self.family)
            .field("variant", &self.variant)
            .field("root", &self.root)
            .field("manifest_path", &self.manifest_path)
            .field(
                "verified",
                &matches!(self.proof, NativeAsrModelPackProof::Verified(_)),
            )
            .finish()
    }
}

impl PartialEq for NativeAsrModelPackRef {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.family == other.family
            && self.variant == other.variant
            && self.root == other.root
            && self.manifest_path == other.manifest_path
    }
}

impl Eq for NativeAsrModelPackRef {}

impl NativeAsrModelPackRef {
    /// Build an unverified pack reference for unit fixtures. Product code can
    /// only obtain this type from a verified runtime adapter.
    #[cfg(test)]
    pub(crate) fn new(
        id: impl Into<String>,
        family: impl Into<String>,
        root: impl Into<PathBuf>,
    ) -> Self {
        Self {
            id: id.into(),
            family: family.into(),
            variant: None,
            root: root.into(),
            manifest_path: None,
            proof: NativeAsrModelPackProof::UnverifiedFixture,
        }
    }

    pub(crate) fn from_verified(
        id: impl Into<String>,
        family: impl Into<String>,
        verified_pack: Arc<crate::models::pack_verifier::VerifiedPack>,
    ) -> Self {
        let root = verified_pack
            .preflight()
            .runtime_source()
            .path()
            .to_path_buf();
        Self {
            id: id.into(),
            family: family.into(),
            variant: None,
            root,
            manifest_path: None,
            proof: NativeAsrModelPackProof::Verified(verified_pack),
        }
    }

    pub(crate) fn verified_pack(
        &self,
    ) -> Result<&Arc<crate::models::pack_verifier::VerifiedPack>, NativeAsrError> {
        match &self.proof {
            NativeAsrModelPackProof::Verified(pack) => Ok(pack),
            #[cfg(test)]
            NativeAsrModelPackProof::UnverifiedFixture => Err(NativeAsrError::SessionFailed {
                message: "test-only model-pack reference has no verification proof".to_string(),
            }),
        }
    }

    pub fn with_variant(mut self, variant: impl Into<String>) -> Self {
        self.variant = Some(variant.into());
        self
    }

    pub fn with_manifest_path(mut self, manifest_path: impl Into<PathBuf>) -> Self {
        self.manifest_path = Some(manifest_path.into());
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAsrTensorLayoutRef {
    pub name: String,
    pub format: String,
    pub quantization: Option<String>,
}

impl NativeAsrTensorLayoutRef {
    pub fn new(name: impl Into<String>, format: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            format: format.into(),
            quantization: None,
        }
    }

    pub fn with_quantization(mut self, quantization: impl Into<String>) -> Self {
        self.quantization = Some(quantization.into());
        self
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NativeAsrRequestOptions {
    pub language: Option<String>,
    pub task: Option<TranscriptionTask>,
    pub prompt: Option<String>,
    pub phrase_bias: Option<PhraseBiasConfig>,
    pub inference_threads: Option<u16>,
    /// The single user-facing Voice ID switch: "tell me who is speaking".
    /// One intent, deliberately not split per mechanism -- which segmentation
    /// source runs is decided from the resolved model's
    /// `arch::SpeakerSegmentationSource`, and whether the turns can be matched
    /// to known people additionally depends on an installed speaker embedder.
    pub voice_id: bool,
    /// Anonymous speaker separation without enrolled-person matching. Remote
    /// compute carries this across the native offline round-trip so file
    /// `diarize=true` does not collapse to `SpeakerPlan::Off`.
    pub anonymous_diarize: bool,
    /// Exact speaker-count hint for the external clustering path. Carried with
    /// the Voice ID / anonymous-diarize flags so the server rebuild does not
    /// drop `speakers`.
    pub diarize_speakers: Option<u8>,
    /// Opt-in per-speaker embeddings. Carried across the native offline
    /// round-trip so the server rebuild does not drop
    /// `return_speaker_embeddings`.
    pub return_speaker_embeddings: bool,
    pub speaker_embedding_policy: crate::api::backend::SpeakerEmbeddingPolicy,
    pub partial_results: bool,
    pub word_timestamps: bool,
    /// Opt-in `--word-timestamps=aligned` / `word_aligned` refinement tier;
    /// see `TranscriptionRequest::word_timestamps_refine`. Offline-only:
    /// streaming sessions never consult this field.
    pub word_timestamps_refine: bool,
    /// Public execution target, including a physical GPU id. When set, native
    /// streaming uses Exact pin instead of the coarse hardware target.
    pub execution_target: Option<crate::ExecutionTarget>,
}

impl NativeAsrRequestOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_language(mut self, language: Option<String>) -> Self {
        self.language = language;
        self
    }

    pub fn with_task(mut self, task: Option<TranscriptionTask>) -> Self {
        self.task = task;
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

    pub fn with_voice_id(mut self, voice_id: bool) -> Self {
        self.voice_id = voice_id;
        self
    }

    pub fn with_anonymous_diarize(mut self, anonymous_diarize: bool) -> Self {
        self.anonymous_diarize = anonymous_diarize;
        self
    }

    pub fn with_diarize_speakers(mut self, diarize_speakers: Option<u8>) -> Self {
        self.diarize_speakers = diarize_speakers;
        self
    }

    pub fn with_speaker_embedding_policy(
        mut self,
        policy: crate::api::backend::SpeakerEmbeddingPolicy,
    ) -> Self {
        self.speaker_embedding_policy = policy;
        self
    }

    pub fn with_return_speaker_embeddings(mut self, return_speaker_embeddings: bool) -> Self {
        self.return_speaker_embeddings = return_speaker_embeddings;
        self
    }

    pub fn with_partial_results(mut self, partial_results: bool) -> Self {
        self.partial_results = partial_results;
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

    pub fn with_execution_target(
        mut self,
        execution_target: Option<crate::ExecutionTarget>,
    ) -> Self {
        self.execution_target = execution_target;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeAsrOfflineRequest {
    /// Audio input: a real file, in-memory samples with no file, or a file
    /// whose decode source is already-prepared in-memory samples.
    pub input: crate::TranscriptionInput,
    pub options: NativeAsrRequestOptions,
    pub rumble: crate::RumbleOptions,
    /// Request-specific optional postprocessing, preserved across adapter dispatch.
    pub punctuate: bool,
    pub timeline_precision: crate::subtitle::TimelinePrecisionPolicy,
    pub needs_subtitle_export: bool,
    pub longform: Option<LongFormOptions>,
    pub display_file_name: Option<String>,
    /// Which call path built this request -- carried through to
    /// [`crate::TranscriptionRequest::source`] by
    /// `native_offline_request_to_transcription_request` for the
    /// `stage=request_context` `daemon.log` line. Defaults to
    /// [`RequestSource::Unspecified`]; callers set it via [`Self::with_source`].
    pub source: RequestSource,
    /// The *source* audio's real sample rate/channel count, before this
    /// crate's normalization pipeline resamples/downmixes -- same
    /// "probed/known, never fabricated" contract as
    /// [`crate::TranscriptionRequest::source_sample_rate_hz`], which this
    /// carries through to.
    pub source_sample_rate_hz: Option<u32>,
    pub source_channels: Option<u16>,
    /// The source file's container/codec extension, same
    /// "probed/known, never fabricated" contract as
    /// [`crate::TranscriptionRequest::source_container`], which this carries
    /// through to.
    pub source_container: Option<String>,
    /// Persisted host preference for the recording-level activity model. This
    /// is carried across the server's native offline adapter round-trip; it is
    /// not exposed as a multipart/per-job option.
    #[doc(hidden)]
    pub voice_id_segmenter: crate::config::VoiceIdSegmenterPreference,
    /// Persisted speaker-embedder preference carried across the server's
    /// native offline adapter round-trip.
    #[doc(hidden)]
    pub voice_id_embedder: crate::config::VoiceIdEmbedderPreference,
    /// Cancel/pause/resume control and request id for this decode -- same
    /// "explicit, never TLS" contract as
    /// [`crate::TranscriptionRequest::execution_context`], which this carries
    /// through to via `native_offline_request_to_transcription_request`.
    pub execution_context: Arc<crate::RequestExecutionContext>,
    /// The operator's per-model native-session admission width (the server's
    /// `--max-native-sessions-per-model`), carried through to
    /// [`crate::TranscriptionRequest::serve_batch_max_native_sessions`] via
    /// `native_offline_request_to_transcription_request` so the concurrent
    /// serve-batch decode policy survives this offline round-trip. Without it
    /// the rebuilt request defaults to `None`, `native_transcribe` reads a
    /// serial width of 1, and serve-batch never engages on the server path.
    /// `None` leaves the consumer at its serial default.
    pub serve_batch_max_native_sessions: Option<usize>,
    /// Optional public execution target, including a physical GPU id. When
    /// set, native transcribe uses this instead of the coarse hardware target
    /// so Exact pins survive the offline round-trip.
    pub execution_target: Option<crate::ExecutionTarget>,
}

impl NativeAsrOfflineRequest {
    pub fn new(input_path: impl Into<PathBuf>) -> Self {
        Self::from_input(crate::TranscriptionInput::file(input_path))
    }

    /// Creates a request whose audio is only the supplied in-memory 16 kHz
    /// mono f32 samples; no file path is carried or ever opened.
    pub fn from_samples(samples: impl Into<Arc<Vec<f32>>>) -> Self {
        Self::from_input(crate::TranscriptionInput::Samples(samples.into()))
    }

    fn from_input(input: crate::TranscriptionInput) -> Self {
        Self {
            input,
            options: NativeAsrRequestOptions::default(),
            punctuate: true,
            rumble: Default::default(),
            timeline_precision: crate::subtitle::TimelinePrecisionPolicy::Auto,
            needs_subtitle_export: false,
            longform: None,
            display_file_name: None,
            source: RequestSource::default(),
            source_sample_rate_hz: None,
            source_channels: None,
            source_container: None,
            voice_id_segmenter: crate::config::VoiceIdSegmenterPreference::Auto,
            voice_id_embedder: crate::config::VoiceIdEmbedderPreference::ReDimNet2,
            execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                "NativeAsrOfflineRequest::new()'s pre-opt-in default; a caller needing \
                 cancellation attaches a real context via with_execution_context",
            )),
            serve_batch_max_native_sessions: None,
            execution_target: None,
        }
    }

    /// Attaches in-memory samples so the native backend can skip re-reading
    /// a file from disk -- see [`crate::TranscriptionInput`].
    pub fn with_prepared_samples(mut self, prepared_samples: Option<Arc<Vec<f32>>>) -> Self {
        self.input = self.input.with_prepared_samples(prepared_samples);
        self
    }

    #[doc(hidden)]
    pub fn with_voice_id_segmenter(
        mut self,
        preference: crate::config::VoiceIdSegmenterPreference,
    ) -> Self {
        self.voice_id_segmenter = preference;
        self
    }

    #[doc(hidden)]
    pub fn with_voice_id_embedder(
        mut self,
        preference: crate::config::VoiceIdEmbedderPreference,
    ) -> Self {
        self.voice_id_embedder = preference;
        self
    }

    /// Attaches the explicit cancel/pause/resume context for this request.
    pub fn with_execution_context(
        mut self,
        execution_context: Arc<crate::RequestExecutionContext>,
    ) -> Self {
        self.execution_context = execution_context;
        self
    }

    pub fn with_execution_target(
        mut self,
        execution_target: Option<crate::ExecutionTarget>,
    ) -> Self {
        self.execution_target = execution_target;
        self
    }

    /// Carries the server's per-model native-session admission width so the
    /// serve-batch concurrent-decode policy survives the offline round-trip --
    /// see the field's doc comment.
    pub fn with_serve_batch_max_native_sessions(
        mut self,
        max_native_sessions: Option<usize>,
    ) -> Self {
        self.serve_batch_max_native_sessions = max_native_sessions;
        self
    }

    pub fn with_options(mut self, options: NativeAsrRequestOptions) -> Self {
        self.options = options;
        self
    }

    pub fn with_longform(mut self, longform: Option<LongFormOptions>) -> Self {
        self.longform = longform;
        self
    }

    pub fn with_display_file_name(mut self, display_file_name: Option<String>) -> Self {
        self.display_file_name = display_file_name;
        self
    }

    pub fn with_source(mut self, source: RequestSource) -> Self {
        self.source = source;
        self
    }

    /// Sets the source audio's real sample rate/channel count. Pass `None`
    /// for either when it is genuinely unknown -- never a normalization
    /// constant; see this field's doc comment.
    pub fn with_source_audio_format(
        mut self,
        sample_rate_hz: Option<u32>,
        channels: Option<u16>,
    ) -> Self {
        self.source_sample_rate_hz = sample_rate_hz;
        self.source_channels = channels;
        self
    }

    /// Sets the source file's container/codec extension. Pass the raw
    /// extension (e.g. `"m4a"`) or `None` when genuinely unknown -- never
    /// the file name.
    pub fn with_source_container(mut self, container: Option<String>) -> Self {
        self.source_container = container;
        self
    }
}

impl From<crate::TranscriptionRequest> for NativeAsrOfflineRequest {
    fn from(request: crate::TranscriptionRequest) -> Self {
        // Exhaustive transfer: adding a request field must force a decision at
        // this boundary instead of silently restoring a constructor default.
        let crate::TranscriptionRequest {
            input,
            model_id: _,
            model_pack_path: _,
            language,
            task,
            prompt,
            phrase_bias,
            inference_threads,
            execution_target,
            serve_batch_max_native_sessions,
            word_timestamps,
            word_timestamps_refine,
            timeline_precision,
            needs_subtitle_export,
            longform,
            display_file_name,
            voice_id,
            anonymous_diarize,
            return_speaker_embeddings,
            speaker_embedding_policy,
            voice_id_segmenter,
            voice_id_embedder,
            diarize_speakers,
            punctuate,
            rumble,
            source,
            source_sample_rate_hz,
            source_channels,
            source_container,
            execution_context,
        } = request;
        // Pack identity is deliberately supplied by the admitted model adapter,
        // not copied from a caller-provided id or path.
        Self {
            input,
            options: NativeAsrRequestOptions {
                language,
                task,
                prompt,
                phrase_bias,
                inference_threads,
                voice_id,
                anonymous_diarize,
                diarize_speakers,
                return_speaker_embeddings,
                speaker_embedding_policy,
                partial_results: false,
                word_timestamps,
                word_timestamps_refine,
                execution_target: execution_target.clone(),
            },
            punctuate,
            rumble,
            timeline_precision,
            needs_subtitle_export,
            longform,
            display_file_name,
            source,
            source_sample_rate_hz,
            source_channels,
            source_container,
            voice_id_segmenter,
            voice_id_embedder,
            execution_context,
            serve_batch_max_native_sessions,
            execution_target,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeAsrSessionContext {
    pub session_id: RealtimeSessionId,
    pub trace_id: Option<String>,
    pub request_id: Option<String>,
    request_attempt_id: Option<crate::RequestAttemptId>,
    native_execution_receipt: Option<crate::NativeExecutionReceiptCollector>,
    activation_reservation_context: Option<crate::ActivationReservationContext>,
    activation_lane: Option<crate::DefaultModelActivationLane>,
}

impl NativeAsrSessionContext {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: RealtimeSessionId(session_id.into()),
            trace_id: None,
            request_id: None,
            request_attempt_id: None,
            native_execution_receipt: None,
            activation_reservation_context: None,
            activation_lane: None,
        }
    }

    pub fn from_realtime_session_id(session_id: RealtimeSessionId) -> Self {
        Self {
            session_id,
            trace_id: None,
            request_id: None,
            request_attempt_id: None,
            native_execution_receipt: None,
            activation_reservation_context: None,
            activation_lane: None,
        }
    }

    pub fn with_trace_id(mut self, trace_id: Option<String>) -> Self {
        self.trace_id = trace_id;
        self
    }

    pub fn with_request_id(mut self, request_id: Option<String>) -> Self {
        self.request_id = request_id;
        self
    }

    pub fn with_request_attempt_id(mut self, attempt_id: crate::RequestAttemptId) -> Self {
        self.request_attempt_id = Some(attempt_id);
        if let Some(receipt) = self.native_execution_receipt.as_ref() {
            receipt.bind_request_attempt(attempt_id);
        }
        self
    }

    pub fn request_attempt_id(&self) -> Option<crate::RequestAttemptId> {
        self.request_attempt_id
    }

    /// Attach the explicit request-local receipt authority used by strict
    /// warm-up and activation evidence. Ordinary sessions leave this absent.
    pub fn with_native_execution_receipt(
        mut self,
        receipt: crate::NativeExecutionReceiptCollector,
    ) -> Self {
        if let Some(attempt_id) = self.request_attempt_id {
            receipt.bind_request_attempt(attempt_id);
        }
        self.native_execution_receipt = Some(receipt);
        self
    }

    pub(crate) fn native_execution_receipt(
        &self,
    ) -> Option<crate::NativeExecutionReceiptCollector> {
        self.native_execution_receipt.clone()
    }

    pub fn with_activation_reservation_context(
        mut self,
        context: crate::ActivationReservationContext,
    ) -> Self {
        self.activation_reservation_context = Some(context);
        self
    }

    pub(crate) const fn activation_reservation_context(
        &self,
    ) -> Option<crate::ActivationReservationContext> {
        self.activation_reservation_context
    }

    /// Restrict an activation retry to its freshly frozen policy lane. The
    /// session factory revalidates membership in the request's allowed plan.
    pub fn with_activation_lane(mut self, lane: crate::DefaultModelActivationLane) -> Self {
        self.activation_lane = Some(lane);
        self
    }

    pub(crate) fn activation_lane(&self) -> Option<&crate::DefaultModelActivationLane> {
        self.activation_lane.as_ref()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAsrHardwareTarget {
    Auto,
    Cpu,
    Accelerated,
    AppleSilicon,
    NvidiaCuda,
    AmdGpu,
    IntelCpu,
    IntelGpu,
    IntelNpu,
}

impl_enum_str_display!(NativeAsrHardwareTarget {
    Auto => "auto",
    Cpu => "cpu",
    Accelerated => "accelerated",
    AppleSilicon => "apple-silicon",
    NvidiaCuda => "nvidia-cuda",
    AmdGpu => "amd-gpu",
    IntelCpu => "intel-cpu",
    IntelGpu => "intel-gpu",
    IntelNpu => "intel-npu",
});

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeAsrRuntimeReadiness {
    Ready,
    UnsupportedModelPack { reason: String },
    MissingLocalModelAsset { path: PathBuf },
    UnsupportedHardwareTarget { target: NativeAsrHardwareTarget },
    ProviderUnavailable { provider: String },
    BackendDoesNotSupportTrueStreaming { backend: String },
}

impl NativeAsrRuntimeReadiness {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready)
    }
}
