use super::*;

/// Whether the punctuation-restoration stage should attempt to run: the
/// request has not opted out (`punctuate`, the desktop preference toggle) AND
/// the resolved model's `emits_punctuation` capability is honestly `Some(false)`
/// (see [`should_apply_punctuation`]) -- a model that already punctuates, or
/// whose capability is unknown, is never re-punctuated.
pub(super) fn should_run_punctuation_stage(
    punctuate: bool,
    emits_punctuation: Option<bool>,
) -> bool {
    punctuate && should_apply_punctuation(emits_punctuation)
}

/// Punctuation-restoration post-process: runs only for an ASR result the
/// catalog honestly declares unpunctuated, and only when the FireRedPunc
/// capability pack is installed. Fail-closed by design -- a missing pack, a
/// corrupt pack, or a classifier failure all leave `transcription` exactly as
/// the ASR family produced it rather than crashing the request or fabricating
/// punctuation; the native backend never downloads this pack.
#[cfg(test)]
pub(super) fn apply_punctuation_stage_if_applicable(
    transcription: Transcription,
    emits_punctuation: Option<bool>,
    punctuate: bool,
    backend: crate::ggml_runtime::GgmlCpuGraphBackend,
) -> Transcription {
    if !should_run_punctuation_stage(punctuate, emits_punctuation) {
        return transcription;
    }
    let Some(punc_pack_path) = resolve_firered_punc_pack_path() else {
        return transcription;
    };
    let Ok(runtime) = FireRedPuncRuntime::from_pack(&punc_pack_path, backend) else {
        return transcription;
    };
    punctuate_transcription_segments(transcription, &runtime)
}

pub(super) fn apply_punctuation_stage_with_policy(
    transcription: Transcription,
    emits_punctuation: Option<bool>,
    punctuate: bool,
    execution_services: &NativeExecutionServices,
    request_intent: &ExecutionIntent,
    execution_context: &crate::RequestExecutionContext,
    progress: &ProgressReporter,
) -> Result<Transcription, BackendError> {
    if execution_context.is_canceled() {
        return Err(BackendError::TranscriptionCanceled);
    }
    if !should_run_punctuation_stage(punctuate, emits_punctuation) {
        return Ok(transcription);
    }
    progress.enter_stage(TranscriptionStage::Punctuate);
    let Some(punc_pack_path) = resolve_firered_punc_pack_path() else {
        return Ok(transcription);
    };
    let Ok(verified_pack) = PackVerifier.verify_candidate(PackCandidate::new(&punc_pack_path))
    else {
        return Ok(transcription);
    };
    if !matches!(
        verified_pack.route(),
        PackRoute::Aux {
            kind: AuxPackKind::Punctuation,
            ..
        }
    ) {
        return Ok(transcription);
    }
    let prepared_preflight = verified_pack.preflight();
    let prepared_content_id = prepared_preflight.runtime_source.content_id().to_string();
    let execution_plan = resolve_auxiliary_execution_plan(
        execution_services,
        crate::models::firered_punc::config::FIRERED_PUNC_ARCHITECTURE_VALUE,
        request_intent,
    )?;
    let result = run_auxiliary_stage_with_policy(
        execution_services,
        &execution_plan,
        "firered-punctuation",
        crate::models::native_execution_services::CandidateActivationQuoteSource::Pack(
            verified_pack.clone(),
        ),
        |candidate| {
            // Punctuation is an optional accuracy stage: malformed/missing
            // runtime errors keep the ASR output unchanged. Candidate-local
            // allocator/device failures are still recorded by the graph
            // boundary; the stage policy sees that typed side channel and
            // retries instead of silently accepting the no-op.
            let runtime = match load_actor(
                execution_services,
                prepared_preflight,
                &prepared_content_id,
                candidate,
            ) {
                Ok(runtime) => runtime,
                Err(error)
                    if execution_context.is_canceled()
                        || is_cooperative_cancel_reason(&error.to_string()) =>
                {
                    return Err(BackendError::TranscriptionCanceled);
                }
                Err(_) => return Ok(transcription.clone()),
            };
            punctuate_transcription_segments_with_actor(
                transcription.clone(),
                &runtime,
                execution_context,
                progress,
            )
        },
    );
    let out = finish_optional_punctuation_stage(transcription, result)?;
    progress.complete_stage();
    Ok(out)
}

/// Product-policy boundary for FireRedPunc. The planner has already exhausted
/// only semantics-equivalent execution candidates when it returns
/// `CandidatesExhausted`; because punctuation is an automatic enhancement,
/// that expected resource failure (or an ordinary optional-model failure)
/// preserves the ASR result. Internal planner invariants remain fatal.
pub(super) fn finish_optional_punctuation_stage(
    original: Transcription,
    result: Result<Transcription, PolicyResolvedAuxRuntimeError<BackendError>>,
) -> Result<Transcription, BackendError> {
    match result {
        Ok(punctuated) => Ok(punctuated),
        Err(error) if optional_punctuation_failure_disables_stage(&error) => {
            crate::stage_timing::log_detail_event(
                "native_transcribe",
                format_args!(
                    "stage=auxiliary_execution_candidate event=disabled auxiliary_stage=firered-punctuation reason={error}"
                ),
            );
            Ok(original)
        }
        Err(error) => Err(required_auxiliary_stage_error(error)),
    }
}

fn optional_punctuation_failure_disables_stage(
    error: &PolicyResolvedAuxRuntimeError<BackendError>,
) -> bool {
    match error {
        PolicyResolvedAuxRuntimeError::Operation(BackendError::TranscriptionCanceled) => false,
        PolicyResolvedAuxRuntimeError::Operation(_)
        | PolicyResolvedAuxRuntimeError::CandidatesExhausted { .. } => true,
        PolicyResolvedAuxRuntimeError::CandidateFailed { .. } => false,
        PolicyResolvedAuxRuntimeError::EmptyPlan { .. } => false,
    }
}

/// Restores punctuation on each finalized segment's text independently (the
/// stage's documented "finalize-only, per segment" contract -- see
/// `crate::punctuation`'s module docs) and rebuilds the top-level `text` field
/// from the punctuated segments the same way the longform assembler does
/// (trim, drop empties, join at script-aware boundaries), so the punctuated text and
/// segments stay consistent. A segment whose classifier call fails keeps its
/// original (unpunctuated) text -- fail-closed per segment rather than
/// aborting the whole transcript.
#[cfg(test)]
fn punctuate_transcription_segments(
    mut transcription: Transcription,
    runtime: &FireRedPuncRuntime,
) -> Transcription {
    for segment in &mut transcription.segments {
        if let Ok(punctuated) = runtime.punctuate(&segment.text) {
            segment.text = punctuated;
        }
    }
    transcription.text = crate::transcript_text::join_segment_texts(
        transcription
            .segments
            .iter()
            .map(|segment| segment.text.as_str()),
    );
    transcription
}

fn punctuate_transcription_segments_with_actor(
    mut transcription: Transcription,
    runtime: &FireRedPuncActor,
    execution_context: &crate::RequestExecutionContext,
    progress: &ProgressReporter,
) -> Result<Transcription, BackendError> {
    let total = transcription.segments.len() as u64;
    for (index, segment) in transcription.segments.iter_mut().enumerate() {
        if execution_context.is_canceled() {
            return Err(BackendError::TranscriptionCanceled);
        }
        match punctuate(runtime, &segment.text) {
            Ok(punctuated) => segment.text = punctuated,
            Err(error)
                if execution_context.is_canceled()
                    || is_cooperative_cancel_reason(&error.to_string()) =>
            {
                return Err(BackendError::TranscriptionCanceled);
            }
            Err(_) => {}
        }
        if execution_context.is_canceled() {
            return Err(BackendError::TranscriptionCanceled);
        }
        progress.report_units((index as u64).saturating_add(1), total.max(1));
    }
    transcription.text = crate::transcript_text::join_segment_texts(
        transcription
            .segments
            .iter()
            .map(|segment| segment.text.as_str()),
    );
    Ok(transcription)
}
