//! Fixed, energy, and VAD slice planners: how candidate boundaries are chosen.

use super::{
    AudioSlice, AudioSliceKind, LongFormOptions, LongFormSliceError, LongFormVadProvider,
    LongFormVadSlice, advance_window_start, check_planning_canceled, executor_window_end,
    map_vad_provider_error, max_chunk_samples, rms, seconds_to_samples, silence_threshold_linear,
};

pub(super) fn plan_fixed_slices(
    total_samples: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Vec<AudioSlice> {
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz);
    let overlap_samples = seconds_to_samples(options.overlap_seconds, sample_rate_hz);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    // The true ceiling a chunk may never cross -- same `max_chunk_seconds`
    // reading the energy/VAD planners already bound their forced cuts to
    // (`extend_energy_slices_for_span`'s `hard_end`,
    // `extend_vad_slices_for_span`'s `hard_end`). `options.max_chunk_seconds`
    // is what `apply_encoder_attention_span_longform_safety_policy` clamps
    // down to a `GlobalQuadratic` architecture's declared safe span (and, for
    // families whose dedicated executor also fails closed above that same
    // span with no extra margin, e.g. `mimo_asr`, it clamps to *exactly* the
    // executor's hard per-chunk cap). Merging a short tail into the previous
    // chunk below must never be allowed to push that chunk past this ceiling
    // -- doing so silently produced an over-cap slice that mimo-asr's
    // executor then rejected with a fail-closed 400 (a 30.2s clip: one 30.0s
    // chunk plus a 0.2s tail below `min_chunk_seconds` merged straight into
    // the 30.0s chunk, exceeding mimo-asr's 30.0s cap with zero headroom).
    // firered-llm shares this same encoder-attention-span clamp (also 30.0s)
    // but keeps 10s of margin below its own executor's separate 40.0s hard
    // cap, so this exact 30.2s shape would not have tripped its fail-closed
    // check -- it is bound here anyway because the ceiling this clamps to is
    // the encoder-memory guidance span, not just "whatever the executor
    // happens to still tolerate".
    let max_chunk_samples = max_chunk_samples(options, sample_rate_hz);
    let mut start = 0usize;
    let mut slices: Vec<AudioSlice> = Vec::new();
    while start < total_samples {
        let soft_end = (start + chunk_samples).min(total_samples);
        let end = executor_window_end(start, soft_end, total_samples, max_chunk_samples);
        if end <= start {
            break;
        }
        if end.saturating_sub(start) < min_chunk_samples
            && let Some(last) = slices.last_mut()
            && total_samples.saturating_sub(last.content_start_sample) <= max_chunk_samples
        {
            last.content_end_sample = total_samples;
            break;
        }
        slices.push(AudioSlice {
            index: slices.len(),
            kind: AudioSliceKind::Fixed,
            start_sample: start,
            end_sample: end,
            content_start_sample: start,
            content_end_sample: end,
        });
        if end == total_samples {
            break;
        }
        start = advance_window_start(start, end, overlap_samples);
    }
    slices
}

pub(super) fn plan_energy_slices(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Vec<AudioSlice> {
    let mut slices = Vec::new();
    extend_energy_slices_for_span(
        &mut slices,
        samples,
        0,
        samples.len(),
        sample_rate_hz,
        options,
    );
    slices
}

pub(super) fn extend_energy_slices_for_span(
    slices: &mut Vec<AudioSlice>,
    samples: &[f32],
    span_start: usize,
    span_end: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) {
    if span_end <= span_start {
        return;
    }
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz);
    let max_chunk_samples = max_chunk_samples(options, sample_rate_hz);
    let overlap_samples = seconds_to_samples(options.overlap_seconds, sample_rate_hz);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    let search_samples = seconds_to_samples(options.energy_split_search_seconds, sample_rate_hz);
    let total_samples = samples.len();
    let mut start = span_start.min(total_samples);
    let limit = span_end.min(total_samples);
    while start < limit {
        let hard_end = (start + max_chunk_samples).min(limit);
        let desired = (start + chunk_samples).min(limit);
        if desired == limit {
            let end = executor_window_end(start, desired, limit, max_chunk_samples);
            if end <= start {
                break;
            }
            slices.push(AudioSlice {
                index: slices.len(),
                kind: AudioSliceKind::Energy,
                start_sample: start,
                end_sample: end,
                content_start_sample: start,
                content_end_sample: end,
            });
            if end >= limit {
                break;
            }
            start = advance_window_start(start, end, overlap_samples);
            continue;
        }
        let search_start = desired
            .saturating_sub(search_samples)
            .max(start + min_chunk_samples);
        let search_end = (desired + search_samples).min(hard_end);
        let split = find_lowest_energy_split(samples, search_start, search_end)
            .unwrap_or(desired)
            .max(start + min_chunk_samples)
            .min(hard_end);
        // Overlap gives the next window context, but does not add new audio.
        let end = if hard_end == limit && limit - split < min_chunk_samples {
            limit
        } else {
            split
        };
        slices.push(AudioSlice {
            index: slices.len(),
            kind: AudioSliceKind::Energy,
            start_sample: start,
            end_sample: end,
            content_start_sample: start,
            content_end_sample: end,
        });
        if end >= limit {
            break;
        }
        start = advance_window_start(start, end, overlap_samples);
    }
}

pub(super) fn plan_vad_slices(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    vad_provider: Option<&dyn LongFormVadProvider>,
    canceled: &dyn Fn() -> bool,
) -> Result<Vec<AudioSlice>, LongFormSliceError> {
    check_planning_canceled(canceled)?;
    let Some(provider) = vad_provider else {
        if options.fallback_to_energy_when_vad_unavailable {
            return Ok(plan_energy_slices(samples, sample_rate_hz, options));
        }
        return Err(LongFormSliceError::VadUnavailable);
    };
    let vad_slices = provider
        .compute_speech_slices_cancellable(samples, sample_rate_hz, options, canceled)
        .map_err(map_vad_provider_error)?;
    check_planning_canceled(canceled)?;
    if vad_slices.is_empty() {
        if options.fallback_to_energy_when_vad_empty {
            return Ok(plan_energy_slices(samples, sample_rate_hz, options));
        }
        return Ok(Vec::new());
    }
    let slices = plan_vad_slices_from_speech_spans(samples, sample_rate_hz, options, vad_slices);
    if slices.is_empty() && options.fallback_to_energy_when_vad_empty {
        return Ok(plan_energy_slices(samples, sample_rate_hz, options));
    }
    Ok(slices)
}

pub(super) fn plan_vad_slices_from_speech_spans(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    vad_slices: Vec<LongFormVadSlice>,
) -> Vec<AudioSlice> {
    let max_chunk_samples = max_chunk_samples(options, sample_rate_hz);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    let gap_bridge_samples = coalesce_gap_samples(options, sample_rate_hz);
    // Bridge short breath gaps into continuous-speech regions up to the ceiling,
    // then let the silence-aware force-cut below place chunk boundaries at true
    // low-energy frames. Capping coalescing at `chunk_seconds` (as before) would
    // instead stop a region at whatever raw VAD span end happened to fit under
    // 30s -- a boundary the neural VAD routinely draws mid-word on a quiet
    // fricative, which is then lost between adjacent regions.
    let coalesced_slices = coalesce_vad_slices(
        vad_slices,
        max_chunk_samples,
        min_chunk_samples.max(1),
        gap_bridge_samples,
        samples.len(),
    );
    let mut slices = Vec::new();
    for vad_slice in coalesced_slices {
        if vad_slice.end_sample <= vad_slice.start_sample {
            continue;
        }
        let span_start = vad_slice.start_sample.min(samples.len());
        let span_end = vad_slice.end_sample.min(samples.len());
        extend_vad_slices_for_span(
            &mut slices,
            samples,
            span_start,
            span_end,
            sample_rate_hz,
            options,
        );
    }
    slices
}

/// Force-cut a single coalesced speech region into chunk-sized VAD slices at
/// silence-aware boundaries.
///
/// A region longer than `chunk_seconds` is split at the quietest frame in a
/// search window around the target boundary rather than at the raw arithmetic
/// `start + chunk` sample (which routinely lands mid-word on continuous speech).
/// The region may grow past `chunk_seconds` toward a natural pause, but never
/// beyond `max_chunk_seconds` -- the true ceiling. When no pause exists up to the
/// ceiling the cut is forced through voiced speech at the ceiling, and the
/// overlap into the next slice is widened so the straddling word is re-read whole
/// (the assembler's time-domain overlap trim then drops the redundant re-read).
pub(super) fn extend_vad_slices_for_span(
    slices: &mut Vec<AudioSlice>,
    samples: &[f32],
    span_start: usize,
    span_end: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) {
    if span_end <= span_start {
        return;
    }
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let max_chunk_samples = max_chunk_samples(options, sample_rate_hz);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    let search_samples = seconds_to_samples(options.energy_split_search_seconds, sample_rate_hz);
    let base_overlap_samples = seconds_to_samples(options.overlap_seconds, sample_rate_hz);
    let forced_overlap_samples = forced_cut_overlap_samples(options, sample_rate_hz, chunk_samples);
    let silence_threshold_linear = silence_threshold_linear(options);

    let mut start = span_start;
    while start < span_end {
        let hard_end = (start + max_chunk_samples).min(span_end);
        let desired = (start + chunk_samples).min(span_end);
        if desired >= span_end {
            let end = executor_window_end(start, desired, span_end, max_chunk_samples);
            if end <= start {
                break;
            }
            slices.push(vad_slice(slices.len(), start, end));
            if end >= span_end {
                break;
            }
            start = advance_window_start(start, end, forced_overlap_samples);
            if let Some(last) = slices.last()
                && start <= last.content_start_sample
            {
                start = last.content_end_sample;
            }
            continue;
        }
        let floor = (start + min_chunk_samples).min(hard_end);
        let (split, forced) = choose_forced_cut(
            samples,
            desired,
            hard_end,
            floor,
            search_samples,
            silence_threshold_linear,
        );
        slices.push(vad_slice(slices.len(), start, split));
        if split >= span_end {
            break;
        }
        let overlap = if forced {
            forced_overlap_samples
        } else {
            base_overlap_samples
        };
        start = advance_window_start(start, split, overlap);
    }
}

pub(super) fn vad_slice(index: usize, start_sample: usize, end_sample: usize) -> AudioSlice {
    AudioSlice {
        index,
        kind: AudioSliceKind::Vad,
        start_sample,
        end_sample,
        content_start_sample: start_sample,
        content_end_sample: end_sample,
    }
}

/// Choose a silence-aware split for a speech region that overruns one chunk.
///
/// Returns the split sample plus whether the cut was forced through voiced
/// speech (no pause up to the ceiling), which the caller uses to widen the
/// overlap. Preference order: the quietest genuine pause near the target
/// boundary; else the nearest pause while growing toward the ceiling; else the
/// quietest frame at the ceiling (forced).
pub(super) fn choose_forced_cut(
    samples: &[f32],
    desired: usize,
    hard_end: usize,
    floor: usize,
    search_samples: usize,
    silence_threshold_linear: f32,
) -> (usize, bool) {
    let clamp = |value: usize| value.max(floor).min(hard_end);
    let window_lo = desired.saturating_sub(search_samples).max(floor);
    let window_hi = (desired + search_samples).min(hard_end);
    if let Some((split, split_rms)) = lowest_energy_split_with_rms(samples, window_lo, window_hi)
        && split_rms <= silence_threshold_linear
    {
        return (clamp(split), false);
    }
    if window_hi < hard_end
        && let Some(split) =
            first_low_energy_split(samples, window_hi, hard_end, silence_threshold_linear)
    {
        return (clamp(split), false);
    }
    let ceiling_lo = hard_end.saturating_sub(search_samples).max(floor);
    let split = find_lowest_energy_split(samples, ceiling_lo, hard_end).unwrap_or(hard_end);
    (clamp(split), true)
}

/// Overlap applied when a cut is forced through voiced speech. Widened past the
/// configured overlap so a word straddling the cut is re-read whole in the next
/// slice, but bounded (>= 1s, <= 2s, and always below a full chunk) so slices
/// still advance and the extra audio stays small.
pub(super) fn forced_cut_overlap_samples(
    options: &LongFormOptions,
    sample_rate_hz: u32,
    chunk_samples: usize,
) -> usize {
    let base = seconds_to_samples(options.overlap_seconds, sample_rate_hz);
    let target = seconds_to_samples(1.0, sample_rate_hz);
    let ceiling = seconds_to_samples(2.0, sample_rate_hz);
    let widened = base.max(target).min(ceiling.max(base));
    widened.min(chunk_samples.saturating_sub(1).max(1))
}

pub(super) fn coalesce_vad_slices(
    mut input: Vec<LongFormVadSlice>,
    target_chunk_samples: usize,
    min_chunk_samples: usize,
    gap_bridge_samples: usize,
    total_samples: usize,
) -> Vec<LongFormVadSlice> {
    if input.is_empty() {
        return input;
    }
    input.sort_by_key(|slice| slice.start_sample);
    let mut out = Vec::with_capacity(input.len());
    let mut current = LongFormVadSlice {
        start_sample: input[0].start_sample.min(total_samples),
        end_sample: input[0].end_sample.min(total_samples),
    };
    for next in input.into_iter().skip(1) {
        let next_start = next.start_sample.min(total_samples);
        let next_end = next.end_sample.min(total_samples);
        if next_end <= next_start {
            continue;
        }
        let current_len = current.end_sample.saturating_sub(current.start_sample);
        let merged_len = next_end.saturating_sub(current.start_sample);
        let gap = next_start.saturating_sub(current.end_sample);
        let should_merge = merged_len <= target_chunk_samples
            && (current_len < min_chunk_samples || gap <= gap_bridge_samples);
        if should_merge {
            current.end_sample = current.end_sample.max(next_end);
            continue;
        }
        if current.end_sample > current.start_sample {
            out.push(current);
        }
        current = LongFormVadSlice {
            start_sample: next_start,
            end_sample: next_end,
        };
    }
    if current.end_sample > current.start_sample {
        out.push(current);
    }
    out
}

pub(super) fn vad_coalesce_gap_seconds(options: &LongFormOptions) -> f32 {
    let detector_gap_seconds = options.vad.min_silence_duration_ms as f32 / 1000.0;
    let packing_gap_seconds = (options.chunk_seconds * 0.10).clamp(0.5, 3.0);
    detector_gap_seconds
        .max(packing_gap_seconds)
        .max(options.padding_seconds * 2.0)
        .max(options.overlap_seconds * 2.0)
}

pub(super) fn coalesce_gap_samples(options: &LongFormOptions, sample_rate_hz: u32) -> usize {
    seconds_to_samples(vad_coalesce_gap_seconds(options), sample_rate_hz)
}

pub(super) fn find_lowest_energy_split(samples: &[f32], start: usize, end: usize) -> Option<usize> {
    lowest_energy_split_with_rms(samples, start, end).map(|(index, _)| index)
}

/// Lowest-energy frame midpoint in `[start, end)` together with its RMS, so
/// callers can distinguish a genuine pause (RMS at/below the silence threshold)
/// from a cut forced through voiced speech.
pub(super) fn lowest_energy_split_with_rms(
    samples: &[f32],
    start: usize,
    end: usize,
) -> Option<(usize, f32)> {
    if start >= end {
        return None;
    }
    let frame = 1600usize;
    let mut best = None;
    let mut best_energy = f32::INFINITY;
    let mut index = start;
    while index < end {
        let right = (index + frame).min(samples.len()).min(end);
        if right <= index {
            break;
        }
        let rms = rms(&samples[index..right]);
        if rms < best_energy {
            best_energy = rms;
            best = Some((index + (right - index) / 2, rms));
        }
        index = right;
    }
    best
}

/// Midpoint of the first frame in `[start, end)` whose RMS is at/below the
/// silence threshold, i.e. the nearest natural pause. Used to grow a region
/// toward a real pause rather than jumping to the globally quietest (possibly
/// distant) frame.
pub(super) fn first_low_energy_split(
    samples: &[f32],
    start: usize,
    end: usize,
    silence_threshold_linear: f32,
) -> Option<usize> {
    if start >= end {
        return None;
    }
    let frame = 1600usize;
    let mut index = start;
    while index < end {
        let right = (index + frame).min(samples.len()).min(end);
        if right <= index {
            break;
        }
        if rms(&samples[index..right]) <= silence_threshold_linear {
            return Some(index + (right - index) / 2);
        }
        index = right;
    }
    None
}
