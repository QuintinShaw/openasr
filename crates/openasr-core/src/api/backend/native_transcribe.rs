#[cfg(test)]
use std::sync::{
    atomic::{AtomicBool, AtomicUsize},
    mpsc,
};

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use crate::NATIVE_RUNTIME_MODEL_ID_AUTO;
use crate::api::audio_io::load_wav_16khz_mono_f32_v0;
use crate::arch::{
    DEFAULT_ENCODER_CHUNK_SECONDS, OpenAsrArchitectureRegistry, SpeakerSegmentationSource,
    emits_punctuation_for_model_architecture,
};
use crate::device::{
    execution_policy::{
        AcceleratedDeviceConstraint, ExecutionCandidate, ExecutionCandidateFailure,
        ExecutionIntent, ExecutionPlacement, ExecutionPlan, ExecutionPolicyError,
    },
    execution_route::{ExecutionProvider, enumerate_compute_devices_from_ggml},
};
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig, RequestBackendPreference};
use crate::longform::plan_longform_slices;
use crate::longform::{
    AudioSliceKind, LongFormMode, LongFormSliceError, LongFormSlicePlanningError,
    LongFormVadProvider, SegmentMergePolicy, SegmentTimeDomain, SliceTranscript, TimelineMap,
    TranscriptAssembler, plan_longform_slices_with_materialization_gate,
};
use crate::models::decode_policy_component_registry::{
    BuiltinDecodePolicyLongformProfile, BuiltinDecodePolicyLongformPromptCarryMode,
    resolve_builtin_decode_policy_for_architecture,
};
use crate::models::ggml_asr_executor::OfflineBatching;
use crate::models::ggml_family_adapter::GgmlFamilyAdapterSelectionError;
#[cfg(test)]
use crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source;
use crate::models::runtime_selection_metadata::selection_metadata_from_gguf;
use crate::{DecodeTruncationReason, LongFormOptions};
use crate::{
    GgmlAsrBackendPreference, GgmlAsrExecutionDispatch, GgmlAsrExecutionError,
    GgmlAsrExecutionOptions, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrPreparedAudioView, GgmlFamilyAdapterDescriptor, GgufRuntimeSourcePreflight,
    NativeExecutionServices, OasrV1MetadataError, PcmBuffer, PcmSlice, parse_model_ref,
};

use crate::api::backend::{
    FailureCategory, SpeakerEmbeddingPayload, SpeakerEmbeddingPolicy, log_failure_context,
    log_request_context,
};

use super::{
    BackendError, Transcription, TranscriptionRequest, decode_logits_consumers_for_options,
};
use crate::Segment;
use crate::WordTimestamp;
use crate::api::backend::{
    DecodeSourceAudioRange, DecodeTruncation, TranscriptionLongFormMetadata, TruncatedDecode,
};
use crate::models::firered_punc::pack::resolve_firered_punc_pack_path;
use crate::models::firered_punc::policy_runtime::{FireRedPuncActor, load_actor, punctuate};
#[cfg(test)]
use crate::models::firered_punc::runtime::FireRedPuncRuntime;
use crate::models::policy_resolved_aux_runtime::PolicyResolvedAuxRuntimeError;
use crate::models::qwen::{
    ForcedAlignItem, Qwen3ForcedAlignerSession, forced_aligner_pack, verify_forced_aligner_pack,
    word_list_for_language,
};
use crate::models::{
    aux_pack_registry::AuxPackKind,
    pack_verifier::{PackCandidate, PackRoute, PackVerifier, VerifiedPack},
};
use crate::punctuation::should_apply_punctuation;

#[cfg(test)]
use super::transcription_progress::NativeTranscriptionPhase;
use super::transcription_progress::{
    ProgressBackendClass, ProgressPlan, ProgressPlanInput, ProgressRegistryHandle,
    ProgressReporter, ProgressSegmenterKind, TranscriptionStage, duration_weighted_fraction,
};
#[cfg(test)]
use super::transcription_progress::{
    clear_progress_registry_for_test, native_transcription_progress_for_id,
    progress_registry_test_lock,
};

/// Entry point for the native backend: prepares the ordinary decode/longform
/// result (`run_native_transcription_impl`), then --
/// gated on the resolved model's `emits_punctuation` capability and the
/// request's `punctuate` opt-out -- restores punctuation with the installed
/// FireRedPunc capability pack, then -- only when the request opted into
/// `--word-timestamps=aligned` (`word_timestamps_refine`), or when external
/// speaker attribution discovers a coarse multi-speaker segment -- refines
/// the finished transcript's per-word timestamps with the installed
/// Qwen3-ForcedAligner-0.6B capability pack. Kept as a thin wrapper rather
/// than threading either post-process into the (already long) decode/longform
/// function: both re-read only the finished transcript (the aligner also
/// re-reads the audio file), so neither has a dependency on any intermediate
/// state that function computes. Punctuation runs before the forced-aligner
/// refine so the aligner (and every other downstream consumer) sees the
/// punctuated text.
/// Thin wrapper over [`run_native_transcription_fallible`] that adds exactly
/// one thing: a `stage=transcribe_failure` `daemon.log` line on the `Err`
/// path, carrying the failure's category and the process's current
/// available-memory (and, if applicable, VRAM) reading. Kept as a separate
/// wrapper rather than folding the logging into the fallible function itself
/// so every one of that function's many early-return `?` sites (model
/// resolve, audio prep, capability rejection, decode dispatch, ...) is
/// covered by one log site instead of needing its own.
pub(super) fn run_native_transcription(
    request: TranscriptionRequest,
    execution_services: Arc<NativeExecutionServices>,
) -> Result<Transcription, BackendError> {
    run_native_transcription_with_intent(request, execution_services, None)
}

pub(super) fn run_native_transcription_with_intent(
    request: TranscriptionRequest,
    execution_services: Arc<NativeExecutionServices>,
    execution_intent: Option<ExecutionIntent>,
) -> Result<Transcription, BackendError> {
    run_native_transcription_with_input(
        request,
        &execution_services,
        execution_intent,
        NativeRuntimePackInput::CandidatePath,
    )
}

pub(super) fn run_native_transcription_with_verified_pack(
    request: TranscriptionRequest,
    execution_services: Arc<NativeExecutionServices>,
    execution_intent: Option<ExecutionIntent>,
    verified_pack: Arc<crate::models::pack_verifier::VerifiedPack>,
) -> Result<Transcription, BackendError> {
    run_native_transcription_with_input(
        request,
        &execution_services,
        execution_intent,
        NativeRuntimePackInput::Verified(verified_pack),
    )
}

pub(super) fn run_native_transcription_with_input(
    request: TranscriptionRequest,
    execution_services: &Arc<NativeExecutionServices>,
    execution_intent: Option<ExecutionIntent>,
    input: NativeRuntimePackInput,
) -> Result<Transcription, BackendError> {
    run_native_transcription_fallible_with_input(
        request,
        execution_services,
        execution_intent,
        input,
    )
    .inspect_err(|error| {
        log_failure_context(classify_backend_error_for_failure_log(error), None);
    })
}

pub(super) enum NativeRuntimePackInput {
    /// Untrusted ingress used by the direct `TranscriptionBackend` interface.
    CandidatePath,
    /// Exact open generation already proven while resolving the product
    /// `NativeRuntimeModelAdapter`.
    Verified(Arc<VerifiedPack>),
    /// A command-scoped proof from NativeBackendBatch. Serial requests and
    /// partial windows must be able to reuse the same capacity-keyed actor.
    BatchFile(Arc<VerifiedPack>),
}

/// Returns the audio at `input_path` as 16 kHz mono f32 samples, preferring
/// `prepared_samples` -- already resident in memory when
/// `prepare_audio_input`'s in-process symphonia decode path produced them
/// (see `crate::audio::PreparedAudioInput::samples`) -- over re-reading
/// `input_path` from disk. The WAV-passthrough and external ffmpeg/afconvert
/// conversion paths leave `prepared_samples` unset, so this falls back to the
/// WAV load exactly as before for those.
///
/// The result is an immutable shared PCM owner. Both an already-prepared input
/// and a WAV loaded here enter the same representation; every later consumer
/// receives a cheap range view, so a second reference can never trigger a
/// whole-recording clone.
pub(super) fn resolve_prepared_audio_samples(
    input_path: &Path,
    prepared_samples: Option<Arc<Vec<f32>>>,
) -> Result<PcmBuffer, crate::NativeAsrError> {
    if let Some(samples) = prepared_samples {
        return Ok(PcmBuffer::from_shared(samples));
    }
    load_wav_16khz_mono_f32_v0(
        input_path,
        "Native ASR Core backend",
        "Native ASR Core backend",
    )
    .map(PcmBuffer::from_vec)
}

fn validate_recording_embedder(
    request: &TranscriptionRequest,
    needs_embedder: bool,
) -> Result<(), BackendError> {
    if needs_embedder && !super::recording_embedder_installed(request.voice_id_embedder)? {
        return Err(BackendError::DiarizationNotSupported { backend: "native" });
    }
    Ok(())
}

#[path = "native_transcribe/alignment.rs"]
mod alignment;
#[path = "native_transcribe/batching.rs"]
mod batching;
#[path = "native_transcribe/decode.rs"]
mod decode;
#[path = "native_transcribe/dispatch.rs"]
mod dispatch;
#[path = "native_transcribe/execution.rs"]
mod execution;
#[path = "native_transcribe/finalize.rs"]
mod finalize;
#[path = "native_transcribe/longform.rs"]
mod longform;
#[path = "native_transcribe/model_identity.rs"]
mod model_identity;
#[path = "native_transcribe/pipeline.rs"]
#[cfg(test)]
mod pipeline;
#[path = "native_transcribe/progress.rs"]
mod progress;
#[path = "native_transcribe/punctuation.rs"]
mod punctuation;
#[cfg(test)]
#[path = "native_transcribe/real_slice_parity.rs"]
mod real_slice_parity;
#[path = "native_transcribe/recovery.rs"]
mod recovery;
#[path = "native_transcribe/request.rs"]
mod request;
#[path = "native_transcribe/speakers.rs"]
mod speakers;
#[cfg(test)]
#[path = "native_transcribe/tests.rs"]
mod tests;

pub(crate) use alignment::refine_transcription_word_timestamps_with_forced_aligner_policy;
pub use alignment::{align_plain_transcript_to_audio, refine_existing_transcription_timeline};
pub(super) use batching::file_batch_width;
pub use model_identity::{describe_native_runtime_model_mismatch, native_runtime_model_refs_match};

#[cfg(test)]
use alignment::*;
use batching::*;
use decode::*;
use dispatch::*;
use execution::*;
use finalize::*;
use longform::*;
use model_identity::*;
#[cfg(test)]
use pipeline::*;
use progress::*;
use punctuation::*;
use recovery::*;
use request::*;
use speakers::*;
