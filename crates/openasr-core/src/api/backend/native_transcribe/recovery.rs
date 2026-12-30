use super::*;

pub(super) fn longform_planning_error_to_backend(
    error: LongFormSlicePlanningError<BackendError>,
) -> BackendError {
    match error {
        LongFormSlicePlanningError::Planning(LongFormSliceError::Canceled) => {
            BackendError::TranscriptionCanceled
        }
        LongFormSlicePlanningError::Planning(error) => BackendError::NativeFailClosed {
            reason: format!("could not build longform slice plan: {error}"),
        },
        LongFormSlicePlanningError::PackedAudioAdmission(error) => error,
    }
}

/// Render one truncated slice for the `core.native.decode.truncated`
/// provenance string: `<index>@<seconds>s:<reason>:input=[<start>s,<end>s)`, or `<index>@?:<reason>:input=[<start>s,<end>s)`
/// when the family emits no intra-decode timestamps to anchor it (see
/// [`DecodeTruncation::transcript_covers_up_to_seconds`]). Reporting `?` keeps
/// the missing anchor legible instead of substituting the clip length, which
/// would read as "nothing was lost".
pub(super) fn format_truncated_slice_provenance(
    slice_index: usize,
    truncation: &DecodeTruncation,
    source_audio_range: DecodeSourceAudioRange,
) -> String {
    format!(
        "{slice_index}@{}:{}:input=[{}s,{}s)",
        format_truncation_anchor(truncation),
        truncation.reason.as_str(),
        source_audio_range.start_seconds,
        source_audio_range.end_seconds,
    )
}

pub(super) fn format_truncated_slice_provenance_for_single_pass(
    truncation: &DecodeTruncation,
    source_audio_range: DecodeSourceAudioRange,
) -> String {
    format!(
        "single-pass@{}:{}:input=[{}s,{}s)",
        format_truncation_anchor(truncation),
        truncation.reason.as_str(),
        source_audio_range.start_seconds,
        source_audio_range.end_seconds,
    )
}

/// Map one decode's processed input window back to its original recording.
/// The range deliberately describes the whole window given to the decoder,
/// including any planner overlap, rather than inventing an exact omitted span.
pub(super) fn source_audio_range_for_slice(
    slice: &crate::longform::AudioSlice,
    timeline: &TimelineMap,
) -> DecodeSourceAudioRange {
    const LONGFORM_SAMPLE_RATE_HZ: f32 = 16_000.0;
    DecodeSourceAudioRange {
        start_seconds: timeline
            .map_processed_to_original_seconds(slice.start_sample as f32 / LONGFORM_SAMPLE_RATE_HZ),
        end_seconds: timeline
            .map_processed_to_original_seconds(slice.end_sample as f32 / LONGFORM_SAMPLE_RATE_HZ),
    }
}

fn format_truncation_anchor(truncation: &DecodeTruncation) -> String {
    truncation
        .transcript_covers_up_to_seconds
        .map(|seconds| format!("{seconds:.2}s"))
        .unwrap_or_else(|| "?".to_string())
}

/// Minimum content duration (12 s at 16 kHz) for a `DegenerateRepeatGuard`
/// longform slice to qualify for bounded 1-pass sub-slice tail recovery.
const REPEAT_RECOVERY_MIN_SLICE_SAMPLES: usize = 12 * 16_000;

fn repeat_recovery_sub_slice_options() -> LongFormOptions {
    LongFormOptions {
        mode: LongFormMode::Energy,
        chunk_seconds: 6.0,
        overlap_seconds: 0.0,
        min_chunk_seconds: 2.0,
        max_chunk_seconds: 8.0,
        padding_seconds: 0.0,
        energy_split_search_seconds: 2.0,
        suppress_silent_slices: false,
        carry_prompt_across_slices: false,
        ..LongFormOptions::default()
    }
}

pub(super) struct RepeatRecovery {
    pub(super) parts: Vec<SliceTranscript>,
    // At most one omitted window, since the public range map is keyed by parent index.
    pub(super) gap: Option<crate::longform::AudioSlice>,
}

// Never recurse. Stage all results before committing any text or provenance.
pub(super) fn try_recover_degenerate_repeat_slice(
    audio: &[f32],
    parent: &crate::longform::AudioSlice,
    original: &str,
    truncation: &DecodeTruncation,
    budget: &mut usize,
    mut decode: impl FnMut(&crate::longform::AudioSlice) -> Result<GgmlAsrExecutionResult, BackendError>,
) -> Result<Option<RepeatRecovery>, BackendError> {
    if truncation.reason != DecodeTruncationReason::DegenerateRepeatGuard
        || *budget < 2
        || !(REPEAT_RECOVERY_MIN_SLICE_SAMPLES..=30 * 16000)
            .contains(&parent.content_duration_samples())
    {
        return Ok(None);
    }
    // Preserve signs, decimals, separators and units. Ignore only sentence
    // punctuation and spacing commonly inserted at Chinese slice boundaries.
    let normalize = |text: &str| {
        text.chars()
            .filter(|c| !matches!(c, ' ' | '，' | '。' | '！' | '？'))
            .collect::<String>()
    };
    let prefix = normalize(original);
    if !prefix.chars().any(char::is_alphanumeric) {
        return Ok(None);
    }
    let base = parent.content_start_sample;
    let Some(samples) = audio.get(base..parent.content_end_sample) else {
        return Ok(None);
    };
    let Ok(plan) = plan_longform_slices(samples, 16000, &repeat_recovery_sub_slice_options(), None)
    else {
        return Ok(None);
    };
    if !(2..=(*budget).min(6)).contains(&plan.slices.len()) || plan.processed_audio.is_some() {
        return Ok(None);
    }
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut cursor = base;
    let mut gap = None;
    let mut tail_start = prefix.len();
    for mut slice in plan.slices {
        slice.start_sample += base;
        slice.end_sample += base;
        slice.content_start_sample += base;
        slice.content_end_sample += base;
        if slice.start_sample != cursor || slice.end_sample > parent.content_end_sample {
            return Ok(None);
        }
        cursor = slice.end_sample;
        *budget -= 1;
        // Only explicitly transient dispatch failures can retain the parent.
        // Cancellation, integrity, device and other fail-closed errors propagate.
        let result = match decode(&slice) {
            Err(BackendError::ServeBatchUnavailable {
                retryable: true, ..
            }) => return Ok(None),
            result => result?,
        };
        if let Some(stop) = result.decode_truncation {
            // A single looping middle window may be omitted only after
            // the entire original prefix has been independently recovered.
            if gap.is_some()
                || stop.reason != DecodeTruncationReason::DegenerateRepeatGuard
                || !text.starts_with(&prefix)
            {
                return Ok(None);
            }
            gap = Some(slice);
            tail_start = text.len();
            continue;
        }
        let transcription = result.transcription;
        let part = SliceTranscript {
            slice,
            text: transcription.text,
            segments: transcription.segments,
            time_domain: SegmentTimeDomain::RelativeToSliceInput,
        };
        let words = if part.segments.is_empty() {
            normalize(&part.text)
        } else {
            part.segments
                .iter()
                .map(|seg| normalize(&seg.text))
                .collect()
        };
        // Across an omitted window the decodes are seconds apart. A
        // shared single character there is not an adjacent seam replay.
        let after_gap = gap.is_some() && text.len() == tail_start;
        if !words.chars().any(char::is_alphanumeric)
            || words.char_indices().skip(1).any(|(i, _)| {
                text.ends_with(&words[..i]) && (!after_gap || words[..i].chars().nth(1).is_some())
            })
            || text.ends_with(&words)
        {
            return Ok(None);
        }
        text.push_str(&words);
        if !prefix.starts_with(&text) && !text.starts_with(&prefix) {
            return Ok(None);
        }
        parts.push(part);
    }
    if cursor != parent.content_end_sample
        || !text.get(tail_start..).is_some_and(|tail| {
            let mut content = tail.chars().filter(|c| c.is_alphanumeric());
            content
                .next()
                .is_some_and(|first| content.any(|c| c != first))
                && !text[..tail_start].contains(tail)
        })
    {
        return Ok(None);
    }
    Ok(Some(RepeatRecovery { parts, gap }))
}
