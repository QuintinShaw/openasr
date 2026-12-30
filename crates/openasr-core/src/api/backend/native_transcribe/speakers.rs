use super::*;

pub(super) struct SpeakerFinalizationContext {
    pub(super) attribution: SpeakerAttribution,
    pub(super) embedder: Option<Arc<dyn crate::diarize::embed::SpeakerEmbedder>>,
    pub(super) plan: SpeakerPlan,
    pub(super) scope_by_segment: Vec<Option<usize>>,
    /// Enrolled-person naming. Anonymous remote diarize leaves this off.
    pub(super) name_enrolled: bool,
    /// Built from clustering centroids while the embedder is still live, then
    /// attached after attribution. `None` unless the caller opted in.
    pub(super) speaker_embeddings: Option<SpeakerEmbeddingPayload>,
}

impl SpeakerFinalizationContext {
    /// External Voice ID needs word anchors when a multi-speaker segment must
    /// be split for text ownership. Empty words or present-but-unreliable
    /// anchors both force FA / fail-closed; single-speaker identity alone does not.
    pub(super) fn requires_word_alignment(
        &self,
        transcription: &Transcription,
        word_anchors_reliable: bool,
    ) -> bool {
        self.plan == SpeakerPlan::External
            && crate::diarize::attribution::requires_word_alignment(
                &self.attribution.timeline.turns,
                &transcription.segments,
                word_anchors_reliable,
            )
    }
}

/// Which speaker segmentation source runs for one transcription: the resolved
/// product of "did the user turn Voice ID on" and "where does this family's
/// speaker structure come from". Exactly one source runs, which is what makes
/// speaker labels single-writer -- the bug this type replaces was two derived
/// booleans that could both be live, letting an external pass overwrite labels
/// a family had already produced.
///
/// Identity is deliberately NOT part of the segmentation-source decision:
/// matching recording-local turns to known people is one source-independent
/// stage that runs afterwards (`diarize::voice_id`) and composes with either
/// source. Voice ID is default-off; once explicitly enabled, an installed but
/// unusable required embedder fails closed before speaker results escape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SpeakerPlan {
    /// Voice ID off. No speaker structure reaches the caller -- including for a
    /// family that always writes its own markup, which strips it (see
    /// `models::moss_transcribe_diarize`), so the transcript is
    /// indistinguishable from one produced by a model that cannot separate
    /// speakers at all.
    Off,
    /// The family's own decode carries the turns.
    InDecoder,
    /// A separate recording-level segmenter over the same audio produces the
    /// turns, followed by speaker embedding, clustering and overlap recovery.
    External,
}

impl SpeakerPlan {
    pub(super) fn needs_embedder(self, nemotron: bool, name_enrolled: bool, export: bool) -> bool {
        match self {
            Self::Off => false,
            Self::InDecoder => true,
            Self::External => !nemotron || name_enrolled || export,
        }
    }

    pub(super) fn resolve(voice_id: bool, source: SpeakerSegmentationSource) -> Self {
        match (voice_id, source) {
            (false, _) => Self::Off,
            (true, SpeakerSegmentationSource::InDecoder) => Self::InDecoder,
            (true, SpeakerSegmentationSource::External) => Self::External,
        }
    }
}

pub(super) fn validate_nemotron_plan(
    plan: SpeakerPlan,
    speakers: Option<u8>,
    adapter: &'static str,
) -> Result<(), BackendError> {
    if plan == SpeakerPlan::InDecoder {
        return Err(BackendError::RequestOptionUnsupportedByModel {
            adapter,
            option: "speaker_segmenter",
            reason: "Nemotron cannot replace in-decoder speaker segmentation.",
        });
    }
    if plan == SpeakerPlan::External
        && let Some(count) = speakers
    {
        return Err(BackendError::RequestOptionUnsupportedByModel {
            adapter,
            option: "speakers hint",
            reason: if !(1..=8).contains(&count) {
                "Nemotron supports one to eight speakers with automatic detection only."
            } else {
                "Nemotron detects speakers automatically and cannot enforce an exact speaker count."
            },
        });
    }
    Ok(())
}

pub(super) fn reject_return_speaker_embeddings_for_plan(
    return_speaker_embeddings: bool,
    speaker_plan: SpeakerPlan,
    adapter_id: &'static str,
) -> Result<(), BackendError> {
    if !return_speaker_embeddings {
        return Ok(());
    }
    match speaker_plan {
        SpeakerPlan::Off => Err(BackendError::SpeakerEmbeddingsRequireDiarization),
        SpeakerPlan::InDecoder => Err(BackendError::RequestOptionUnsupportedByModel {
            adapter: adapter_id,
            option: "return_speaker_embeddings",
            reason: "The model separates speakers in-decoder and does not produce clustering centroids; this request does not compute embeddings.",
        }),
        SpeakerPlan::External => Ok(()),
    }
}

/// Copy clustering centroids onto the transcript only when the caller opted in
/// *and* the plan actually produced them. Either condition alone must omit the
/// payload: diarize-without-vectors is the default success path, and an
/// embeddings opt-in on a non-external plan is rejected earlier.
pub(super) fn speaker_embeddings_payload(
    policy: Option<SpeakerEmbeddingPolicy>,
    speaker_plan: SpeakerPlan,
    timeline: &crate::diarize::contract::SpeakerTimeline,
    embedder: Option<&dyn crate::diarize::embed::SpeakerEmbedder>,
) -> Result<Option<SpeakerEmbeddingPayload>, BackendError> {
    if let Some(policy) = policy.filter(|_| speaker_plan == SpeakerPlan::External) {
        let embedder =
            embedder.ok_or(BackendError::DiarizationNotSupported { backend: "native" })?;
        if policy == SpeakerEmbeddingPolicy::Strict
            && timeline.turns.is_empty()
            && timeline.centroids.is_empty()
        {
            return Ok(None);
        }
        SpeakerEmbeddingPayload::export(timeline, embedder, policy).map(Some)
    } else {
        Ok(None)
    }
}

pub(super) fn voice_id_audio_view(
    audio: &PcmBuffer,
    speaker_plan: SpeakerPlan,
) -> Option<PcmSlice> {
    (speaker_plan != SpeakerPlan::Off).then(|| audio.full_slice())
}

pub(super) fn forced_aligner_audio_view(audio: &PcmBuffer, refine: bool) -> Option<PcmSlice> {
    refine.then(|| audio.full_slice())
}

/// Recording-local speaker turns normalized from the selected segmentation
/// source plus identities resolved directly from clean timeline windows.
#[derive(Default)]
pub(super) struct SpeakerAttribution {
    pub(super) timeline: crate::diarize::contract::SpeakerTimeline,
    pub(super) identities: BTreeMap<
        crate::diarize::contract::SpeakerId,
        crate::diarize::enrollment::SpeakerDisplayAssignment,
    >,
    pub(super) unnamed_speakers: Vec<crate::diarize::voice_id::UnnamedSpeaker>,
    pub(super) _turn_budget: crate::diarize::nemotron::TurnBudget,
}

/// Diarize the prepared audio into recording-local speaker turns, then match
/// enrolled people from those turns when enrolled naming is on. Anonymous
/// diarize (`!name_enrolled`) keeps `SPEAKER_XX` labels and never opens the
/// operator person store. All external protocol details stay behind
/// `ExternalDiarizer`; this layer only consumes normalized turns and centroids.
pub(super) fn compute_speaker_attribution(
    diarizer: &crate::diarize::external::ExternalDiarizer,
    samples: PcmSlice,
    embedder: &dyn crate::diarize::embed::SpeakerEmbedder,
    hint: crate::diarize::contract::DiarizeHint,
    name_enrolled: bool,
    execution_context: &crate::RequestExecutionContext,
    progress: &ProgressReporter,
) -> Result<SpeakerAttribution, BackendError> {
    let total_started = Instant::now();
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    progress.enter_stage(TranscriptionStage::Diarize);
    // External diarization has two heavyweight, independently bounded loops:
    // activity windows and ReDimNet embedding windows. Report both instead of
    // reaching 100% after segmentation and appearing stalled during embedding.
    // The split is a calibrated work share; movement within each share is
    // driven only by completed production work units.
    let segmenter = progress_segmenter_kind_for_provider(diarizer.segmenter_provider());
    let segment_share = external_diarization_segment_share(segmenter);
    let segment_progress = progress.clone();
    let segment_observer = crate::api::backend::WorkProgressObserver::new(move |done, total| {
        segment_progress.report_fraction(segment_share * completed_work_fraction(done, total));
    });
    let embedding_progress = progress.clone();
    let embedding_observer = crate::api::backend::WorkProgressObserver::new(move |done, total| {
        embedding_progress.report_fraction(external_diarization_embedding_progress(
            segment_share,
            done,
            total,
        ));
    });
    let timeline = diarizer
        .diarize_with_progress(
            samples.clone(),
            16_000,
            hint,
            &|| execution_context.is_canceled(),
            crate::diarize::external::ExternalDiarizationProgress::new(
                &segment_observer,
                &embedding_observer,
            ),
        )
        .map_err(external_diarization_error_to_backend)?;
    finish_speaker_attribution(
        timeline,
        samples,
        Some(embedder),
        name_enrolled,
        None,
        execution_context,
        progress,
        total_started,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_speaker_attribution(
    mut timeline: crate::diarize::contract::SpeakerTimeline,
    samples: PcmSlice,
    embedder: Option<&dyn crate::diarize::embed::SpeakerEmbedder>,
    name_enrolled: bool,
    export_policy: Option<SpeakerEmbeddingPolicy>,
    execution_context: &crate::RequestExecutionContext,
    progress: &ProgressReporter,
    total_started: Instant,
) -> Result<SpeakerAttribution, BackendError> {
    progress.complete_stage();
    crate::stage_timing::log_detail_stage(
        "speaker_attribution",
        "diarization",
        total_started.elapsed(),
    );
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    let speaker_count = timeline
        .turns
        .iter()
        .map(|t| t.speaker)
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    if crate::diarize::debug::diarize_debug_enabled() {
        eprintln!(
            "openasr_diarize_debug stage=batch turns={} speakers={}",
            timeline.turns.len(),
            speaker_count
        );
        for turn in &timeline.turns {
            eprintln!(
                "openasr_diarize_debug stage=batch turn start={:.2} end={:.2} speaker={} overlap={}",
                turn.range.start_s,
                turn.range.end_s,
                turn.speaker.label(),
                turn.overlap
            );
        }
    }
    if !name_enrolled && export_policy.is_none() {
        crate::stage_timing::log_detail_event(
            "speaker_attribution",
            format_args!(
                "stage=complete speakers={} named=0 unnamed={} duration_ms={:.3}",
                speaker_count,
                speaker_count,
                total_started.elapsed().as_secs_f64() * 1000.0,
            ),
        );
        return Ok(SpeakerAttribution {
            _turn_budget: Default::default(),
            timeline,
            identities: BTreeMap::new(),
            unnamed_speakers: Vec::new(),
        });
    }
    progress.enter_stage(TranscriptionStage::IdentifySpeakers);
    let identity_progress = progress.clone();
    let identity_observer = crate::api::backend::WorkProgressObserver::new(move |done, total| {
        identity_progress.report_units(done as u64, total.max(1) as u64);
    });
    let identity_started = Instant::now();
    let identity =
        crate::diarize::voice_id::resolve_timeline_identities_with_embedder_and_progress(
            embedder.ok_or(BackendError::DiarizationNotSupported { backend: "native" })?,
            &timeline,
            samples.as_slice(),
            name_enrolled,
            export_policy,
            Some(&identity_observer),
        )
        .map_err(speaker_identity_error_to_backend)?;
    if export_policy.is_some() {
        timeline.centroids = identity.export_centroids;
    }
    progress.complete_stage();
    crate::stage_timing::log_detail_stage(
        "speaker_attribution",
        "identity",
        identity_started.elapsed(),
    );
    crate::stage_timing::log_detail_event(
        "speaker_attribution",
        format_args!(
            "stage=complete speakers={} named={} unnamed={} duration_ms={:.3}",
            speaker_count,
            identity
                .assignments
                .len()
                .saturating_sub(identity.unnamed_speakers.len()),
            identity.unnamed_speakers.len(),
            total_started.elapsed().as_secs_f64() * 1000.0,
        ),
    );
    Ok(SpeakerAttribution {
        _turn_budget: Default::default(),
        timeline,
        identities: identity.assignments,
        unnamed_speakers: identity.unnamed_speakers,
    })
}

pub(super) fn completed_work_fraction(completed: usize, total: usize) -> f32 {
    if total == 0 {
        1.0
    } else {
        (completed as f32 / total as f32).clamp(0.0, 1.0)
    }
}

pub(super) const EXTERNAL_DIARIZATION_EMBEDDING_END: f32 = 0.98;

pub(super) fn external_diarization_embedding_progress(
    segment_share: f32,
    completed: usize,
    total: usize,
) -> f32 {
    segment_share
        + (EXTERNAL_DIARIZATION_EMBEDDING_END - segment_share)
            * completed_work_fraction(completed, total)
}

pub(super) fn external_diarization_segment_share(segmenter: ProgressSegmenterKind) -> f32 {
    match segmenter {
        // Fifteen-minute production-geometry measurements put Segmentation3
        // at roughly 34% of segment+embed compute and DiariZen Metal at 50%.
        // Rounded shares are deliberately stable across hosts; actual window
        // and embedding completion, not wall-clock interpolation, moves them.
        ProgressSegmenterKind::Segmentation3_0 | ProgressSegmenterKind::Auto => 0.34,
        ProgressSegmenterKind::DiariZen => 0.51,
        ProgressSegmenterKind::Nemotron => 1.0,
    }
}

pub(super) fn external_diarization_error_to_backend(
    error: crate::diarize::external::ExternalDiarizationError,
) -> BackendError {
    use crate::diarize::external::ExternalDiarizationError;
    use crate::diarize::segment::SegmentError;

    match error {
        ExternalDiarizationError::Canceled
        | ExternalDiarizationError::Segmenter(SegmentError::Canceled) => {
            BackendError::TranscriptionCanceled
        }
        ExternalDiarizationError::Segmenter(SegmentError::MissingPack { .. }) => {
            BackendError::DiarizationSegmenterUnavailable
        }
        error => BackendError::ExternalDiarizationFailed {
            reason: error.to_string(),
        },
    }
}

pub(super) fn speaker_identity_error_to_backend(
    error: crate::diarize::voice_id::SpeakerIdentityError,
) -> BackendError {
    match error {
        crate::diarize::voice_id::SpeakerIdentityError::Canceled => {
            BackendError::TranscriptionCanceled
        }
        error => BackendError::VoiceIdIdentityFailed(error),
    }
}

/// Attribute recording-level speaker turns onto decoded segments. This is
/// deliberately separate from cue re-segmentation: identity resolution needs
/// the original assembled-segment boundaries and exact decode-scope
/// provenance, while subtitle cue splitting is presentation-only and copies
/// the resolved speaker fields afterwards.
pub(super) fn apply_speaker_attribution(
    mut transcription: Transcription,
    attribution: &SpeakerAttribution,
) -> Result<Transcription, BackendError> {
    if !attribution.timeline.turns.is_empty() {
        transcription.segments = crate::diarize::attribution::assign_speakers(
            &attribution.timeline.turns,
            std::mem::take(&mut transcription.segments),
            &attribution.identities,
        )
        .map_err(|error| BackendError::WordTimestampAlignmentFailed {
            reason: error.to_string(),
        })?;
    }
    Ok(transcription)
}
