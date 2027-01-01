//! Packed-audio layout: merge kept speech, materialize compact audio, and pack windows.

use super::super::timeline::{TimelineAnchor, TimelineMap};
use super::super::vad::EnergyLongFormVadProvider;
use super::modes::{choose_forced_cut, coalesce_gap_samples, coalesce_vad_slices};
use super::{
    AudioSlice, AudioSliceKind, LongFormOptions, LongFormPlanningLayout, LongFormSliceError,
    LongFormVadProvider, LongFormVadSlice, PackedAudioMaterializationPlan, advance_window_start,
    check_planning_canceled, executor_window_end, map_vad_provider_error, max_chunk_samples,
    seconds_to_samples, silence_threshold_linear,
};

pub(super) fn plan_packed_energy_layout(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    canceled: &dyn Fn() -> bool,
) -> Result<Option<LongFormPlanningLayout>, LongFormSliceError> {
    let provider = EnergyLongFormVadProvider;
    let speech_spans = provider
        .compute_speech_slices_cancellable(samples, sample_rate_hz, options, canceled)
        .map_err(map_vad_provider_error)?;
    check_planning_canceled(canceled)?;
    Ok(plan_packed_layout_from_speech_spans(
        samples,
        sample_rate_hz,
        options,
        AudioSliceKind::Energy,
        speech_spans,
    ))
}

pub(super) fn plan_packed_layout_from_speech_spans(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    kind: AudioSliceKind,
    speech_spans: Vec<LongFormVadSlice>,
) -> Option<LongFormPlanningLayout> {
    if speech_spans.len() < 2 {
        return None;
    }
    let max_chunk_samples = max_chunk_samples(options, sample_rate_hz);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz).max(1);
    let gap_bridge_samples = coalesce_gap_samples(options, sample_rate_hz);
    // Only genuine long pauses (> the coalesce gap) should end a kept region and
    // be elided. Short breath gaps are bridged up to the ceiling so a region that
    // spans them stays intact; the silence-aware packer below then places window
    // boundaries at true low-energy frames rather than eliding a quiet word tail
    // that the neural VAD happened to leave in a short gap.
    let keep_spans = coalesce_vad_slices(
        speech_spans,
        max_chunk_samples,
        min_chunk_samples,
        gap_bridge_samples,
        samples.len(),
    );
    let pad_samples = seconds_to_samples(options.padding_seconds, sample_rate_hz);
    let padded_spans = expand_and_merge_keep_spans(keep_spans, samples.len(), pad_samples);
    let (processed_audio, timeline, packed_spans) = build_packed_audio_materialization_plan(
        &padded_spans,
        samples.len(),
        sample_rate_hz,
        options,
    )?;
    let mut packed_options = options.clone();
    packed_options.padding_seconds = 0.0;
    let packed_windows = pack_processed_spans_into_windows(
        &packed_spans,
        sample_rate_hz,
        &packed_options,
        samples,
        &timeline,
    );
    let slices: Vec<AudioSlice> = packed_windows
        .into_iter()
        .enumerate()
        .map(|(index, window)| AudioSlice {
            index,
            kind,
            start_sample: window.start_sample,
            end_sample: window.end_sample,
            content_start_sample: window.start_sample,
            content_end_sample: window.end_sample,
        })
        .collect();
    if slices.is_empty() {
        return None;
    }
    Some(LongFormPlanningLayout {
        slices,
        packed_audio_plan: Some(processed_audio),
        timeline,
        selection_provenance: Vec::new(),
    })
}

pub(super) fn expand_and_merge_keep_spans(
    spans: Vec<LongFormVadSlice>,
    total_samples: usize,
    pad_samples: usize,
) -> Vec<LongFormVadSlice> {
    let mut expanded: Vec<LongFormVadSlice> = Vec::with_capacity(spans.len());
    for span in spans {
        if span.end_sample <= span.start_sample {
            continue;
        }
        let start_sample = span.start_sample.saturating_sub(pad_samples);
        let end_sample = (span.end_sample + pad_samples).min(total_samples);
        if let Some(previous) = expanded.last_mut()
            && start_sample <= previous.end_sample
        {
            previous.end_sample = previous.end_sample.max(end_sample);
            continue;
        }
        expanded.push(LongFormVadSlice {
            start_sample,
            end_sample,
        });
    }
    expanded
}

pub(super) fn build_packed_audio_materialization_plan(
    spans: &[LongFormVadSlice],
    total_samples: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Option<(
    PackedAudioMaterializationPlan,
    TimelineMap,
    Vec<LongFormVadSlice>,
)> {
    if spans.is_empty() {
        return None;
    }
    let seam_seconds = options.padding_seconds.clamp(0.05, 0.20);
    let seam_samples = seconds_to_samples(seam_seconds, sample_rate_hz);
    let mut processed_spans = Vec::with_capacity(spans.len());
    let mut anchors = Vec::with_capacity(spans.len() * 3);
    let mut previous_original_end = 0usize;
    let mut cursor = 0usize;
    for (index, span) in spans.iter().enumerate() {
        if span.end_sample <= span.start_sample || span.end_sample > total_samples {
            continue;
        }
        if index == 0 {
            anchors.push(timeline_anchor_from_samples(
                0,
                span.start_sample,
                sample_rate_hz,
            ));
        } else {
            anchors.push(timeline_anchor_from_samples(
                cursor,
                previous_original_end,
                sample_rate_hz,
            ));
            cursor += seam_samples;
            anchors.push(timeline_anchor_from_samples(
                cursor,
                span.start_sample,
                sample_rate_hz,
            ));
        }
        let processed_start = cursor;
        cursor += span.end_sample.saturating_sub(span.start_sample);
        processed_spans.push(LongFormVadSlice {
            start_sample: processed_start,
            end_sample: cursor,
        });
        anchors.push(timeline_anchor_from_samples(
            cursor,
            span.end_sample,
            sample_rate_hz,
        ));
        previous_original_end = span.end_sample;
    }
    if cursor == 0 {
        return None;
    }
    Some((
        PackedAudioMaterializationPlan {
            spans: spans.to_vec(),
            seam_samples,
            processed_samples: cursor,
        },
        TimelineMap::from_anchors(anchors),
        processed_spans,
    ))
}

pub(super) fn pack_processed_spans_into_windows(
    spans: &[LongFormVadSlice],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    samples: &[f32],
    timeline: &TimelineMap,
) -> Vec<LongFormVadSlice> {
    if spans.is_empty() {
        return Vec::new();
    }
    let target_chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz).max(1);
    // The hard ceiling is the same integer sample count the decoder-state
    // envelope uses. Soft target (`chunk_seconds`) may still cut on already
    // subdivided span boundaries; overflow stays on the processed cursor.
    let max_chunk_samples = max_chunk_samples(options, sample_rate_hz);
    let overlap_samples = seconds_to_samples(options.overlap_seconds, sample_rate_hz)
        .min(target_chunk_samples.saturating_sub(1));
    // A single processed span longer than one chunk (a continuous-speech region
    // bridged across breath gaps) has no interior span boundary to pack against,
    // so split it at silence-aware frames in the original audio. This keeps packed
    // window edges off mid-word positions, honoring the same low-energy-cut and
    // max_chunk-ceiling rules as the identity path.
    let subdivided =
        subdivide_processed_spans_silence_aware(spans, sample_rate_hz, options, samples, timeline);
    if subdivided.is_empty() {
        return Vec::new();
    }
    let limit = subdivided
        .last()
        .expect("non-empty subdivided spans")
        .end_sample;
    let mut start = subdivided[0].start_sample;
    let mut windows = Vec::new();
    while start < limit {
        let end = packed_window_end(
            start,
            limit,
            target_chunk_samples,
            max_chunk_samples,
            min_chunk_samples,
            &subdivided,
        );
        if end <= start {
            break;
        }
        let remaining = limit.saturating_sub(end);
        let end = if remaining > 0
            && remaining < min_chunk_samples
            && limit.saturating_sub(start) <= max_chunk_samples
        {
            limit
        } else {
            end
        };
        windows.push(LongFormVadSlice {
            start_sample: start,
            end_sample: end,
        });
        if end >= limit {
            break;
        }
        start = advance_window_start(start, end, overlap_samples);
    }
    windows
}

/// Latest legal processed end for a packed window starting at `start`.
///
/// Soft cuts prefer already-subdivided span boundaries at `target_chunk_samples`.
/// The executor ceiling `start + max_chunk_samples` is never crossed; remainder
/// stays on the caller cursor. Seam samples between processed spans sit inside
/// `[start, end)` and count against the ceiling.
pub(super) fn packed_window_end(
    start: usize,
    limit: usize,
    target_chunk_samples: usize,
    max_chunk_samples: usize,
    min_chunk_samples: usize,
    subdivided: &[LongFormVadSlice],
) -> usize {
    let hard_end = start.saturating_add(max_chunk_samples).min(limit);
    let desired = (start + target_chunk_samples).min(hard_end);
    let mut current_end = start;
    for span in subdivided {
        if span.end_sample <= start {
            continue;
        }
        let prospective_end = span.end_sample.min(limit);
        let current_len = current_end.saturating_sub(start);
        if prospective_end > hard_end {
            if current_end > start && current_len >= min_chunk_samples {
                return current_end.min(hard_end);
            }
            return hard_end;
        }
        if prospective_end > desired && current_len >= min_chunk_samples {
            return current_end;
        }
        current_end = prospective_end;
        if current_end >= hard_end {
            return hard_end;
        }
    }
    if current_end > start {
        current_end.min(hard_end)
    } else {
        hard_end
    }
}

/// Split each processed span longer than one chunk into chunk-sized sub-spans at
/// silence-aware boundaries. The split points are found in the original audio
/// (a single processed span maps affinely back to a contiguous original region,
/// since seams only ever sit between spans) and mapped back into processed
/// coordinates. Sub-spans are contiguous; the packer above applies the overlap.
pub(super) fn subdivide_processed_spans_silence_aware(
    spans: &[LongFormVadSlice],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    samples: &[f32],
    timeline: &TimelineMap,
) -> Vec<LongFormVadSlice> {
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let max_chunk_samples = max_chunk_samples(options, sample_rate_hz);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    let search_samples = seconds_to_samples(options.energy_split_search_seconds, sample_rate_hz);
    let silence_threshold_linear = silence_threshold_linear(options);
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        let span_len = span.end_sample.saturating_sub(span.start_sample);
        if span_len <= chunk_samples.min(max_chunk_samples) {
            out.push(span.clone());
            continue;
        }
        let processed_start_seconds = span.start_sample as f32 / sample_rate_hz as f32;
        let original_start = (timeline.map_processed_to_original_seconds(processed_start_seconds)
            * sample_rate_hz as f32)
            .round()
            .max(0.0) as usize;
        let processed_to_original = original_start as isize - span.start_sample as isize;
        let to_original =
            |processed: usize| (processed as isize + processed_to_original).max(0) as usize;
        let to_processed = |original: usize| {
            (original as isize - processed_to_original).max(span.start_sample as isize) as usize
        };
        let mut start = span.start_sample;
        while start < span.end_sample {
            let hard_end = (start + max_chunk_samples).min(span.end_sample);
            let desired = (start + chunk_samples).min(span.end_sample);
            if desired >= span.end_sample {
                let end = executor_window_end(start, desired, span.end_sample, max_chunk_samples);
                if end <= start {
                    break;
                }
                out.push(LongFormVadSlice {
                    start_sample: start,
                    end_sample: end,
                });
                if end >= span.end_sample {
                    break;
                }
                start = end;
                continue;
            }
            let floor = (start + min_chunk_samples).min(hard_end);
            let (original_split, _forced) = choose_forced_cut(
                samples,
                to_original(desired),
                to_original(hard_end),
                to_original(floor),
                search_samples,
                silence_threshold_linear,
            );
            let split = to_processed(original_split).clamp(start + 1, hard_end);
            out.push(LongFormVadSlice {
                start_sample: start,
                end_sample: split,
            });
            start = split;
        }
    }
    out
}

pub(super) fn timeline_anchor_from_samples(
    processed_sample: usize,
    original_sample: usize,
    sample_rate_hz: u32,
) -> TimelineAnchor {
    TimelineAnchor {
        processed_seconds: processed_sample as f32 / sample_rate_hz as f32,
        original_seconds: original_sample as f32 / sample_rate_hz as f32,
    }
}
