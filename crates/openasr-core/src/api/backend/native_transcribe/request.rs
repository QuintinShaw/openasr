use super::*;

/// The offline decode result plus the immutable facts selected during the one
/// model preflight. Post-processing consumes this outcome rather than opening
/// the primary model path again to rediscover a descriptor capability.
pub(super) struct NativeTranscriptionOutcome {
    pub(super) transcription: Transcription,
    pub(super) prepared_audio: PcmBuffer,
    pub(super) emits_punctuation: Option<bool>,
    pub(super) word_timestamp_source: crate::arch::WordTimestampSource,
    pub(super) speaker_finalization: SpeakerFinalizationContext,
    /// Resolved progress weights (actual backend + segmenter after prepare).
    pub(super) progress_backend: ProgressBackendClass,
    pub(super) progress_segmenter: ProgressSegmenterKind,
}

/// Coarse [`FailureCategory`] bucket for a final `BackendError`. Candidate
/// retry decisions use the typed attempt-local failure sink and never this
/// diagnostic classification.
pub(super) fn classify_backend_error_for_failure_log(error: &BackendError) -> FailureCategory {
    match error {
        BackendError::NativeUnsupportedInputFormat { .. } => FailureCategory::AudioIo,
        BackendError::NativeModelPackPathRequired
        | BackendError::NativeModelPackPathRejected { .. }
        | BackendError::NativeModelSelectionMismatch { .. } => FailureCategory::ModelResolve,
        BackendError::VoiceIdUnsupportedForRealtime { .. }
        | BackendError::DiarizationNotSupported { .. }
        | BackendError::DiarizationSegmenterUnavailable
        | BackendError::VoiceIdIdentityFailed(_)
        | BackendError::DiarizeSpeakersRequiresDiarization
        | BackendError::SpeakerEmbeddingsRequireDiarization
        | BackendError::PhraseBiasNotSupported { .. }
        | BackendError::AdapterNotSupported { .. }
        | BackendError::PhraseBiasUnsupportedByModel { .. }
        | BackendError::RequestOptionUnsupportedByModel { .. }
        | BackendError::WordTimestampAlignmentRequiresWordTimestamps
        | BackendError::WordTimestampAlignmentPackMissing { .. }
        | BackendError::ExecutionDeviceNotFound { .. }
        | BackendError::ExecutionDeviceNotAddressable { .. }
        | BackendError::ExecutionDeviceInitFailed { .. } => FailureCategory::UnsupportedCapability,
        BackendError::TranscriptionCanceled => FailureCategory::Canceled,
        BackendError::ServeBatchUnavailable { .. } => FailureCategory::Transient,
        // A pre-emptive admission rejection of the same failure class a raw
        // ggml allocation error represents, just caught before the graph
        // build instead of during it.
        BackendError::NativeInsufficientHostMemory { .. } => FailureCategory::Alloc,
        BackendError::NativeFailClosed { .. }
        | BackendError::ExternalDiarizationFailed { .. }
        | BackendError::WordTimestampAlignmentFailed { .. } => FailureCategory::Decode,
    }
}

#[cfg(test)]
pub(super) fn run_native_transcription_fallible(
    request: TranscriptionRequest,
    execution_services: &Arc<NativeExecutionServices>,
    execution_intent: Option<ExecutionIntent>,
) -> Result<Transcription, BackendError> {
    run_native_transcription_fallible_with_input(
        request,
        execution_services,
        execution_intent,
        NativeRuntimePackInput::CandidatePath,
    )
}

pub(super) fn run_native_transcription_fallible_with_input(
    request: TranscriptionRequest,
    execution_services: &Arc<NativeExecutionServices>,
    execution_intent: Option<ExecutionIntent>,
    runtime_pack_input: NativeRuntimePackInput,
) -> Result<Transcription, BackendError> {
    // These flags are independently settable by SDKs and request adapters.
    // Reject ambiguous consent before resolving packs or opening Voice ID.
    if request.voice_id && request.anonymous_diarize {
        return Err(BackendError::NativeFailClosed {
            reason: "voice_id and anonymous_diarize are mutually exclusive.".to_string(),
        });
    }
    if let Some(requested) = request.diarize_speakers {
        let max = crate::diarize::contract::MAX_DIARIZATION_SPEAKERS;
        if !(1..=max).contains(&requested) {
            return Err(BackendError::NativeFailClosed {
                reason: format!(
                    "The speakers hint must be between 1 and {max}, got {requested}. The request was rejected instead of silently clamping it to a different diarization workload."
                ),
            });
        }
    }
    if (request.voice_id
        || (request.anonymous_diarize
            && request.voice_id_segmenter == crate::config::VoiceIdSegmenterPreference::Nemotron))
        && !request.source.supports_recording_voice_id()
    {
        return Err(BackendError::VoiceIdUnsupportedForRealtime {
            request_source: request.source.as_log_label(),
        });
    }
    if request.return_speaker_embeddings && !request.voice_id && !request.anonymous_diarize {
        return Err(BackendError::SpeakerEmbeddingsRequireDiarization);
    }
    let refine = request.word_timestamps_refine;
    if refine && !request.word_timestamps {
        return Err(BackendError::WordTimestampAlignmentRequiresWordTimestamps);
    }
    // Captured before `request` is moved into `run_native_transcription_impl`
    // below: `publish_align_progress` after that call still needs this
    // request's transcription id.
    let execution_context = Arc::clone(&request.execution_context);
    // Own graph-level cancellation at the shared native-core boundary. Every
    // caller that supplies a cancellable context now publishes the request's
    // flag for synchronous graph compute on this thread; detached contexts
    // remain callback-free. Concurrent longform workers install the same flag
    // separately because TLS does not cross thread boundaries.
    let _abort_callback_guard = execution_context
        .control
        .arm_for_native_decode_if_cancellable();
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    // Spans the whole run so this request's progress-registry entry is removed
    // on every exit (completion, cancel, error, panic unwind).
    let _progress_handle = ProgressRegistryHandle::new(execution_context.request_id.clone());
    let language_hint = request.language.clone();
    let punctuate = request.punctuate;
    let explicit_refine = request.word_timestamps_refine;
    let timeline_precision = request.timeline_precision;
    let needs_subtitle_export = request.needs_subtitle_export;
    let request_word_timestamps = request.word_timestamps;
    let voice_id = request.voice_id || request.anonymous_diarize;
    let may_align = request_may_need_align(&request);
    let segmenter_kind = ProgressSegmenterKind::from_preference(request.voice_id_segmenter);
    // Every independent native model stage resolves from this same immutable
    // product intent. Each stage still owns its own capability matrix and
    // candidate transaction; no auxiliary model inherits a coarse backend or
    // re-reads process defaults after the main ASR dispatch completes.
    let request_execution_intent = execution_intent
        .clone()
        .unwrap_or_else(|| request_execution_intent(request.execution_target.clone()));
    let backend_class = progress_backend_class(&request_execution_intent);
    // Provisional plan: duration and external-diarize are refined inside impl
    // once audio is prepared and the family speaker plan is known. Stages that
    // cannot run stay off the plan so their weight never dilutes overall.
    let provisional_plan = ProgressPlan::build(ProgressPlanInput {
        audio_duration_s: 0.0,
        voice_id,
        external_diarize: voice_id, // refined to external-only after family select
        segmenter: segmenter_kind,
        punctuate: false, // refined after emits_punctuation is known
        align: may_align,
        backend: backend_class,
        persist: false,
    });
    let progress =
        ProgressReporter::install(execution_context.request_id.clone(), provisional_plan);
    // Coarse per-request stage timing: "inference" spans model resolution +
    // audio prep + decode/longform-assembly; "postprocess" covers punctuation
    // and forced-align.
    let inference_started = Instant::now();
    let NativeTranscriptionOutcome {
        transcription,
        prepared_audio,
        emits_punctuation,
        word_timestamp_source,
        speaker_finalization,
        progress_backend: backend_class,
        progress_segmenter: segmenter_kind,
    } = run_native_transcription_impl(
        request,
        execution_services,
        Some(request_execution_intent.clone()),
        runtime_pack_input,
        &progress,
    )?;
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    crate::stage_timing::log_stage(
        "native_transcribe",
        "inference",
        inference_started.elapsed(),
    );
    let postprocess_started = Instant::now();
    let will_punctuate = should_run_punctuation_stage(punctuate, emits_punctuation);
    // Rebuild plan with known duration / punctuation before postprocess so
    // overall weights match the stages that will actually run. Align weight
    // stays if `may_align`; if the decision later skips align, project simply
    // finishes the remaining bar without inventing intermediate ticks.
    // Backend class and segmenter kind are the values resolved inside impl
    // (actual accelerated device + prepared DiariZen/pyannote), not the
    // provisional request preference / intent-only Auto mapping.
    let audio_duration_s = prepared_audio.len() as f32 / 16_000.0;
    let external_diarize = speaker_finalization.plan == SpeakerPlan::External;
    let voice_id = speaker_finalization.plan != SpeakerPlan::Off;
    progress.replace_plan(ProgressPlan::build(ProgressPlanInput {
        audio_duration_s,
        voice_id,
        external_diarize,
        segmenter: segmenter_kind,
        punctuate: will_punctuate,
        align: may_align,
        backend: backend_class,
        persist: false,
    }));
    let transcription = apply_punctuation_stage_with_policy(
        transcription,
        emits_punctuation,
        punctuate,
        execution_services,
        &request_execution_intent,
        execution_context.as_ref(),
        &progress,
    )?;
    let native_validation = crate::subtitle::validate_native_word_anchors(
        &transcription,
        audio_duration_s,
        word_timestamp_source,
    );
    let voice_id_needs_align = speaker_finalization
        .requires_word_alignment(&transcription, native_validation.is_reliable());
    let align_decision = crate::subtitle::decide_forced_alignment(
        timeline_precision,
        explicit_refine,
        voice_id_needs_align,
        needs_subtitle_export,
        &native_validation,
    );
    let mut timeline_quality = if align_decision.native_reliable {
        crate::subtitle::TimelineQuality::NativeReliable
    } else {
        crate::subtitle::TimelineQuality::NativeApproximate
    };
    let transcription = if align_decision.need_align {
        // Forced alignment is a separate heavyweight model phase. Unload idle
        // primary ASR caches so the aligner can quote its graph against free
        // headroom. V1 realigns the whole transcript when validation fails.
        execution_services.unload_idle_native_model_runtime_caches();
        if !may_align {
            // Late decision to align: ensure plan carries align weight.
            progress.replace_plan(ProgressPlan::build(ProgressPlanInput {
                audio_duration_s,
                voice_id,
                external_diarize,
                segmenter: segmenter_kind,
                punctuate: will_punctuate,
                align: true,
                backend: backend_class,
                persist: false,
            }));
        }
        let refined = refine_transcription_word_timestamps_with_forced_aligner_policy(
            transcription,
            forced_aligner_audio_view(&prepared_audio, true)
                .expect("enabled forced alignment retains the normalized PCM view"),
            language_hint.as_deref(),
            execution_services,
            &request_execution_intent,
            execution_context.as_ref(),
            Some(&progress),
            crate::subtitle::ForcedAlignmentFailurePolicy::DegradeToApproximate,
        )?;
        timeline_quality = refined
            .timeline_quality
            .unwrap_or(crate::subtitle::TimelineQuality::ForcedAligned);
        refined
    } else if may_align {
        // Planned align was skipped: drop its weight so overall can finish.
        progress.replace_plan(ProgressPlan::build(ProgressPlanInput {
            audio_duration_s,
            voice_id,
            external_diarize,
            segmenter: segmenter_kind,
            punctuate: will_punctuate,
            align: false,
            backend: backend_class,
            persist: false,
        }));
        transcription
    } else {
        transcription
    };
    let result = finalize_native_transcription(
        transcription,
        &speaker_finalization,
        prepared_audio.as_slice(),
        timeline_quality,
        request_word_timestamps,
        explicit_refine,
        timeline_precision,
        &progress,
    );
    crate::stage_timing::log_stage(
        "native_transcribe",
        "postprocess",
        postprocess_started.elapsed(),
    );
    if execution_context.is_canceled() {
        Err(BackendError::TranscriptionCanceled)
    } else {
        result
    }
}
