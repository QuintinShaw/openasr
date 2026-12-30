use super::*;

/// Normalize decode output before transcript-aware post-processing. Punctuation
/// and forced alignment need stable segment clocks and the reported language,
/// but speaker attribution must wait until both have finished.
pub(super) fn prepare_native_transcription(
    transcription: Transcription,
    audio_duration_seconds: f32,
    longform_metadata: Option<TranscriptionLongFormMetadata>,
    reported_language: Option<String>,
    truncated_decodes: Vec<TruncatedDecode>,
) -> Transcription {
    let mut transcription = with_longform_metadata(
        normalize_transcription_segments(transcription, 0.0, audio_duration_seconds),
        longform_metadata,
    );
    debug_assert!(
        transcription.truncated_decodes.is_empty(),
        "prepare_native_transcription overwrites truncated_decodes; the incoming transcription must not already carry any"
    );
    transcription.truncated_decodes = truncated_decodes;
    with_reported_language(transcription, reported_language)
}

/// Complete speaker attribution and identity only after punctuation and any
/// required word alignment have run. This ordering is the contract: external
/// timelines may require word anchors to project a coarse ASR segment without
/// losing speaker turns. After identity, project the dual reading + subtitle
/// views from the attributed word timeline.
///
/// InDecoder progress order: Decode -> Punctuate -> Align -> Identify -> Project.
pub(super) fn finalize_native_transcription(
    mut transcription: Transcription,
    speaker: &SpeakerFinalizationContext,
    prepared_audio: &[f32],
    timeline_quality: crate::subtitle::TimelineQuality,
    request_word_timestamps: bool,
    explicit_refine: bool,
    timeline_precision: crate::subtitle::TimelinePrecisionPolicy,
    progress: &ProgressReporter,
) -> Result<Transcription, BackendError> {
    if speaker.plan == SpeakerPlan::External {
        transcription = apply_speaker_attribution(transcription, &speaker.attribution)?;
    }
    match speaker.plan {
        SpeakerPlan::InDecoder if speaker.name_enrolled => {
            // Each independently decoded slice is a label scope. The shared
            // identity stage disambiguates those local counters, gathers
            // acoustic evidence, stitches matching voices, and names enrolled
            // people. Runs after punctuate/align (plan order:
            // Decode -> Punctuate -> Align -> Identify -> Project) with real
            // batch sub-progress.
            progress.enter_stage(TranscriptionStage::IdentifySpeakers);
            let identity_progress = progress.clone();
            let identity_observer =
                crate::api::backend::WorkProgressObserver::new(move |done, total| {
                    identity_progress.report_units(done as u64, total.max(1) as u64);
                });
            let mut scopes = speaker_scopes_by_provenance(
                &mut transcription.segments,
                &speaker.scope_by_segment,
                prepared_audio,
            )?;
            let embedder =
                speaker
                    .embedder
                    .as_deref()
                    .ok_or(BackendError::VoiceIdIdentityFailed(
                        crate::diarize::voice_id::SpeakerIdentityError::EmbedderPackMissing,
                    ))?;
            transcription.unnamed_speakers =
                crate::diarize::voice_id::name_speakers_across_scopes_with_embedder_and_progress(
                    embedder,
                    &mut scopes,
                    Some(&identity_observer),
                )
                .map_err(speaker_identity_error_to_backend)?;
            progress.complete_stage();
        }
        SpeakerPlan::External => {
            // External identity was resolved directly from the canonical
            // speaker timeline before ASR attribution. Never rebuild its audio
            // evidence from transcript segments: coarse ASR segments can span
            // several speakers even when the timeline is correct.
            transcription.unnamed_speakers = speaker.attribution.unnamed_speakers.clone();
            transcription.speaker_embeddings = speaker.speaker_embeddings.clone();
        }
        SpeakerPlan::Off => {
            transcription.unnamed_speakers.clear();
        }
        SpeakerPlan::InDecoder => {}
    }
    // Identity runs before reading/cue projection. Besides avoiding redundant
    // embedding work over presentation-only cue fragments, this preserves the
    // exact one-to-one alignment between assembled in-decoder segments and
    // their decode-scope provenance. Cue splitting copies the resolved speaker
    // identity fields onto every child afterwards.
    //
    // Strip top-level words unless the caller asked to keep them. Words may
    // have been produced by native decode, by Auto/subtitle forced alignment,
    // or by Voice ID packing; cue start/end stay correct either way. Always /
    // explicit refine / requested word timestamps keep words on the wire.
    // Do not gate this on `strip_forced_word_timestamps` alone: that flag only
    // tracks decode-time diarization forcing and would miss Whisper/Auto+SRT
    // whole-document alignment, leaking unrequested per-word arrays.
    let keep_words = request_word_timestamps
        || explicit_refine
        || matches!(
            timeline_precision,
            crate::subtitle::TimelinePrecisionPolicy::Always
        );
    let strip_words = !keep_words;
    let audio_duration_s = prepared_audio.len() as f32 / 16_000.0;
    progress.enter_stage(TranscriptionStage::Project);
    progress.report_fraction(0.0);
    let projected = crate::subtitle::project_transcription(
        transcription,
        crate::subtitle::TimelineProjectOptions {
            timeline_quality,
            strip_words,
            audio_duration_s: Some(audio_duration_s),
        },
    );
    progress.report_fraction(1.0);
    progress.complete_stage();
    Ok(projected)
}

/// Cut time-ordered segments into the exact decode scopes that produced them.
///
/// `scope_by_segment` is emitted by [`TranscriptAssembler`] after overlap trim
/// and de-duplication, aligned one-for-one with the final segments. This is a
/// provenance contract, not a time heuristic: a segment retained from an
/// earlier overlapping slice remains in that slice's label namespace even if
/// its midpoint lies after the next slice's content start.
///
/// Every scope shares the whole recording as its `samples`: segment times are
/// already mapped to the original timeline by the assembler, so they index
/// straight into it. Empty decoded slices simply leave no group; scope numbers
/// may therefore skip but must never move backwards.
pub(super) fn speaker_scopes_by_provenance<'a>(
    segments: &'a mut [Segment],
    scope_by_segment: &[Option<usize>],
    samples: &'a [f32],
) -> Result<Vec<crate::diarize::voice_id::SpeakerScope<'a>>, BackendError> {
    if scope_by_segment.is_empty() {
        return Ok(vec![crate::diarize::voice_id::SpeakerScope {
            segments,
            samples,
        }]);
    }
    if scope_by_segment.len() != segments.len() {
        return Err(BackendError::VoiceIdIdentityFailed(
            crate::diarize::voice_id::SpeakerIdentityError::InvalidScopeProvenance {
                reason: format!(
                    "{} scope entries for {} assembled segments",
                    scope_by_segment.len(),
                    segments.len()
                ),
            },
        ));
    }
    let mut lengths = Vec::new();
    let mut previous_scope = None;
    for scope in scope_by_segment {
        let scope = scope.ok_or_else(|| {
            BackendError::VoiceIdIdentityFailed(
                crate::diarize::voice_id::SpeakerIdentityError::InvalidScopeProvenance {
                    reason: "an assembled in-decoder segment has no decode scope".to_string(),
                },
            )
        })?;
        match previous_scope {
            None => lengths.push(1usize),
            Some(previous) if scope == previous => {
                *lengths.last_mut().expect("a previous scope has a length") += 1;
            }
            Some(previous) if scope > previous => lengths.push(1usize),
            Some(previous) => {
                return Err(BackendError::VoiceIdIdentityFailed(
                    crate::diarize::voice_id::SpeakerIdentityError::InvalidScopeProvenance {
                        reason: format!("decode scope moved backwards from {previous} to {scope}"),
                    },
                ));
            }
        }
        previous_scope = Some(scope);
    }
    let mut scopes = Vec::with_capacity(lengths.len());
    let mut rest = segments;
    for length in lengths {
        let (head, tail) = rest.split_at_mut(length);
        rest = tail;
        scopes.push(crate::diarize::voice_id::SpeakerScope {
            segments: head,
            samples,
        });
    }
    Ok(scopes)
}

/// Stamp the effective source language onto a finished transcription so every
/// exit path of `run_native_transcription` reports the same value (see
/// `crate::models::language::effective_reported_language`).
fn with_reported_language(
    mut transcription: Transcription,
    language: Option<String>,
) -> Transcription {
    // Prefer the request-derived language (explicit / fixed / default); fall back
    // to one the executor itself determined (whisper auto-detect sets the detected
    // code on the transcription it returns).
    let executor_detected = transcription.language.take();
    transcription.language = language.or(executor_detected);
    transcription
}

pub(super) fn normalize_transcription_segments(
    mut transcription: Transcription,
    fallback_start_seconds: f32,
    fallback_end_seconds: f32,
) -> Transcription {
    let mut fallback_start = fallback_start_seconds.max(0.0);
    let mut fallback_end = fallback_end_seconds.max(fallback_start);
    if !fallback_start.is_finite() {
        fallback_start = 0.0;
    }
    if !fallback_end.is_finite() {
        fallback_end = fallback_start;
    }
    let trimmed_text = transcription.text.trim().to_string();
    if transcription.segments.is_empty() {
        if trimmed_text.is_empty() {
            transcription.text = String::new();
            return transcription;
        }
        transcription.text = trimmed_text.clone();
        transcription.segments = vec![Segment {
            start: fallback_start,
            end: fallback_end,
            text: trimmed_text,
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: Vec::new(),
        }];
        return transcription;
    }

    let mut normalized = Vec::with_capacity(transcription.segments.len());
    let mut previous_end = fallback_start;
    for segment in transcription.segments {
        let text = segment.text.trim().to_string();
        if text.is_empty() {
            continue;
        }
        let mut start = if segment.start.is_finite() {
            segment.start.max(0.0)
        } else {
            previous_end
        };
        if start < previous_end {
            start = previous_end;
        }
        let mut end = if segment.end.is_finite() {
            segment.end.max(start)
        } else {
            start
        };
        if end < start {
            end = start;
        }
        normalized.push(Segment {
            start,
            end,
            text,
            speaker: segment.speaker,
            speaker_label: segment.speaker_label,
            speaker_person_id: segment.speaker_person_id,
            speaker_snapshot_label: segment.speaker_snapshot_label,
            words: segment.words,
        });
        previous_end = end;
    }

    if normalized.is_empty() {
        if trimmed_text.is_empty() {
            transcription.text = String::new();
            transcription.segments = Vec::new();
            return transcription;
        }
        transcription.text = trimmed_text.clone();
        transcription.segments = vec![Segment {
            start: fallback_start,
            end: fallback_end,
            text: trimmed_text,
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: Vec::new(),
        }];
        return transcription;
    }

    if normalized.len() == 1
        && fallback_end > fallback_start
        && normalized[0].end.is_finite()
        && normalized[0].end < (fallback_end * 0.95)
    {
        normalized[0].start = normalized[0].start.min(fallback_start);
        normalized[0].end = fallback_end.max(normalized[0].start);
    }

    transcription.segments = normalized;
    if trimmed_text.is_empty() {
        transcription.text = crate::transcript_text::join_segment_texts(
            transcription
                .segments
                .iter()
                .map(|segment| segment.text.as_str()),
        );
    } else {
        transcription.text = trimmed_text;
    }
    transcription
}
