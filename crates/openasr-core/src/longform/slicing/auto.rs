//! Auto-mode candidate generation, audibility guards, and score-based selection.

use super::super::audibility::{AUDIBILITY_CRITERION_LABEL, AudibilityReference, linear_to_dbfs};
use super::super::duration::executor_window_limit_samples_checked;
use super::modes::{plan_energy_slices, plan_fixed_slices, plan_vad_slices_from_speech_spans};
use super::packed::{plan_packed_energy_layout, plan_packed_layout_from_speech_spans};
use super::{
    AudioSlice, AudioSliceKind, LongFormOptions, LongFormPlanningLayout, LongFormSliceError,
    LongFormVadProvider, LongFormVadProviderKind, apply_padding, check_planning_canceled,
    full_slice, layout_from_identity_slices, layout_uses_packed_timeline, map_vad_provider_error,
    rms, seconds_to_samples,
};

#[derive(Debug)]
pub(super) struct AutoPlanCandidate {
    pub(super) kind: AudioSliceKind,
    pub(super) score: u128,
    pub(super) processed_samples: usize,
    pub(super) short_slice_penalty: usize,
    pub(super) boundary_penalty: usize,
    pub(super) elision_penalty: usize,
    pub(super) gap_edge_penalty: usize,
    pub(super) seam_penalty: usize,
    pub(super) extra_chunk_penalty: u128,
    pub(super) stability_bias: u128,
    pub(super) contextual_credit: u128,
    pub(super) contextual_penalty: u128,
    pub(super) layout: LongFormPlanningLayout,
}

pub(super) fn auto_candidate_timeline_kind(candidate: &AutoPlanCandidate) -> &'static str {
    if layout_uses_packed_timeline(&candidate.layout) {
        "packed"
    } else {
        "identity"
    }
}

pub(super) fn auto_candidate_label(candidate: &AutoPlanCandidate) -> String {
    let kind = match candidate.kind {
        AudioSliceKind::Full => "full",
        AudioSliceKind::Fixed => "fixed",
        AudioSliceKind::Energy => "energy",
        AudioSliceKind::Vad => "vad",
    };
    format!("{kind}-{}", auto_candidate_timeline_kind(candidate))
}

fn auto_candidate_provenance_fields(candidate: &AutoPlanCandidate) -> String {
    format!(
        "{}:score={}:processed_samples={}:chunks={}:short_penalty={}:boundary_penalty={}:elision_penalty={}:gap_edge_penalty={}:seam_penalty={}:chunk_penalty={}:stability_bias={}:contextual_credit={}:contextual_penalty={}",
        auto_candidate_label(candidate),
        candidate.score,
        candidate.processed_samples,
        candidate.layout.slices.len(),
        candidate.short_slice_penalty,
        candidate.boundary_penalty,
        candidate.elision_penalty,
        candidate.gap_edge_penalty,
        candidate.seam_penalty,
        candidate.extra_chunk_penalty,
        candidate.stability_bias,
        candidate.contextual_credit,
        candidate.contextual_penalty,
    )
}

pub(super) fn auto_selection_provenance(candidates: &[AutoPlanCandidate]) -> Vec<String> {
    let mut provenance = Vec::with_capacity(candidates.len().min(4) + 1);
    if let Some(selected) = candidates.first() {
        provenance.push(format!(
            "core.longform.auto.selected:{}",
            auto_candidate_provenance_fields(selected)
        ));
    }
    for (index, candidate) in candidates.iter().take(3).enumerate() {
        provenance.push(format!(
            "core.longform.auto.candidate[{index}]:{}",
            auto_candidate_provenance_fields(candidate)
        ));
    }
    provenance
}

pub(super) fn build_auto_plan_candidate(
    kind: AudioSliceKind,
    layout: LongFormPlanningLayout,
    samples: &[f32],
    total_samples: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> AutoPlanCandidate {
    let processed_samples = estimate_layout_processed_samples(
        &layout,
        total_samples,
        sample_rate_hz,
        options.padding_seconds,
        options.max_chunk_seconds,
    );
    let short_slice_penalty = estimate_short_slice_penalty(&layout.slices, sample_rate_hz, options);
    let boundary_penalty = estimate_boundary_penalty(samples, &layout, sample_rate_hz, options);
    let audibility = layout_audibility_reference(samples, sample_rate_hz, &layout);
    let elision_penalty = estimate_elision_penalty(samples, &layout, &audibility);
    let gap_edge_penalty =
        estimate_gap_edge_penalty(samples, &layout, sample_rate_hz, options, &audibility);
    let seam_penalty = estimate_seam_penalty(&layout, sample_rate_hz, options);
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1) as u128;
    let per_chunk_overhead =
        (chunk_samples / 12).max(seconds_to_samples(1.0, sample_rate_hz).max(1) as u128);
    let extra_chunk_penalty = layout.slices.len().saturating_sub(1) as u128 * per_chunk_overhead;
    let stability_bias = match kind {
        AudioSliceKind::Energy => 0,
        AudioSliceKind::Vad => (chunk_samples / 64).max(1),
        AudioSliceKind::Fixed => (chunk_samples / 48).max(1),
        AudioSliceKind::Full => 0,
    };
    let score = processed_samples as u128
        + short_slice_penalty as u128
        + boundary_penalty as u128
        + elision_penalty as u128
        + gap_edge_penalty as u128
        + seam_penalty as u128
        + extra_chunk_penalty
        + stability_bias;
    AutoPlanCandidate {
        kind,
        score,
        processed_samples,
        short_slice_penalty,
        boundary_penalty,
        elision_penalty,
        gap_edge_penalty,
        seam_penalty,
        extra_chunk_penalty,
        stability_bias,
        contextual_credit: 0,
        contextual_penalty: 0,
        layout,
    }
}

pub(super) fn prune_dominated_vad_candidates(candidates: &mut Vec<AutoPlanCandidate>) {
    if !candidates
        .iter()
        .any(|candidate| candidate.kind == AudioSliceKind::Vad)
    {
        return;
    }
    let energy_candidates: Vec<(bool, usize, usize, usize, usize, usize, usize, usize)> =
        candidates
            .iter()
            .filter(|candidate| candidate.kind == AudioSliceKind::Energy)
            .map(|candidate| {
                (
                    layout_uses_packed_timeline(&candidate.layout),
                    candidate.processed_samples,
                    candidate.layout.slices.len(),
                    candidate.short_slice_penalty,
                    candidate.boundary_penalty,
                    candidate.elision_penalty,
                    candidate.gap_edge_penalty,
                    candidate.seam_penalty,
                )
            })
            .collect();
    candidates.retain(|candidate| {
        if candidate.kind != AudioSliceKind::Vad {
            return true;
        }
        let packed = layout_uses_packed_timeline(&candidate.layout);
        !energy_candidates.iter().any(
            |(
                energy_packed,
                energy_processed,
                energy_chunks,
                energy_short_penalty,
                energy_boundary_penalty,
                energy_elision_penalty,
                energy_gap_edge_penalty,
                energy_seam_penalty,
            )| {
                *energy_packed == packed
                    && *energy_processed <= candidate.processed_samples
                    && *energy_chunks <= candidate.layout.slices.len()
                    && *energy_short_penalty <= candidate.short_slice_penalty
                    && *energy_boundary_penalty <= candidate.boundary_penalty
                    && *energy_elision_penalty <= candidate.elision_penalty
                    && *energy_gap_edge_penalty <= candidate.gap_edge_penalty
                    && *energy_seam_penalty <= candidate.seam_penalty
            },
        )
    });
}

/// The elided (dropped) original-sample-space regions for a candidate's
/// layout: before the first kept span, between kept spans, and after the
/// last one for a packed layout; the analogous gaps between (and around) the
/// planned slices for an identity layout (only `LongFormMode::Vad`'s
/// coalesced-then-force-cut path produces genuine identity-layout gaps --
/// `Energy`/`Fixed` slice contiguously with at most a small overlap, never a
/// gap). Returns `(kept_ranges, dropped_ranges)`.
pub(super) fn candidate_kept_and_dropped_ranges(
    layout: &LongFormPlanningLayout,
    total_samples: usize,
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let mut kept: Vec<(usize, usize)> = if let Some(plan) = layout.packed_audio_plan.as_ref() {
        plan.spans
            .iter()
            .map(|span| {
                (
                    span.start_sample.min(total_samples),
                    span.end_sample.min(total_samples),
                )
            })
            .collect()
    } else {
        layout
            .slices
            .iter()
            .map(|slice| {
                (
                    slice.start_sample.min(total_samples),
                    slice.end_sample.min(total_samples),
                )
            })
            .collect()
    };
    kept.retain(|(start, end)| end > start);
    kept.sort_by_key(|(start, _)| *start);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(kept.len());
    for (start, end) in kept {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
            continue;
        }
        merged.push((start, end));
    }
    let mut dropped = Vec::with_capacity(merged.len().saturating_add(1));
    if merged.is_empty() {
        if total_samples > 0 {
            dropped.push((0, total_samples));
        }
        return (merged, dropped);
    }
    dropped.push((0, merged[0].0));
    for window in merged.windows(2) {
        dropped.push((window[0].1, window[1].0));
    }
    dropped.push((merged[merged.len() - 1].1, total_samples));
    (merged, dropped)
}

/// The audibility reference for one layout: built from the audio and from
/// what the layout keeps, never from `options.energy_silence_threshold_db`.
///
/// This function is the boundary between the two classes of level judgement
/// in this module (see `audibility`'s module docs). Everything that asks
/// "*may* this plan throw this audio away" goes through here; only the code
/// that decides what to keep and where to cut -- `vad.rs`'s gate and
/// `choose_forced_cut`'s split search -- reads the configured silence
/// threshold. Wiring this function to that threshold recreates the closed
/// loop it exists to break.
pub(super) fn layout_audibility_reference(
    samples: &[f32],
    sample_rate_hz: u32,
    layout: &LongFormPlanningLayout,
) -> AudibilityReference {
    let (kept, _) = candidate_kept_and_dropped_ranges(layout, samples.len());
    AudibilityReference::for_plan(samples, sample_rate_hz, &kept)
}

/// What a candidate throws away, when any of it reads as audible. Carried
/// (rather than a bare bool) so the disqualification provenance can say how
/// much was dropped and on what evidence -- a plan that silently loses half a
/// meeting is exactly the failure a bare "disqualified" line cannot explain.
pub(super) struct AudibleDrop {
    pub(super) dropped_total_seconds: f32,
    pub(super) window_start_seconds: f32,
    pub(super) window_end_seconds: f32,
    pub(super) peak_dbfs: f32,
    pub(super) threshold_dbfs: f32,
}

/// `Some` if this candidate's plan drops (elides, or in the identity-layout
/// case simply never slices) a region whose windowed RMS is close enough to
/// this recording's own speech level to be possible speech.
pub(super) fn candidate_drops_audible_content(
    candidate: &AutoPlanCandidate,
    samples: &[f32],
    sample_rate_hz: u32,
) -> Option<AudibleDrop> {
    if samples.is_empty() {
        return None;
    }
    let reference = layout_audibility_reference(samples, sample_rate_hz, &candidate.layout);
    let (_, dropped) = candidate_kept_and_dropped_ranges(&candidate.layout, samples.len());
    let to_seconds = |value: usize| value as f32 / sample_rate_hz as f32;
    let (window_start, window_end, window_rms) = dropped
        .iter()
        .find_map(|(start, end)| reference.find_audible_window(samples, *start, *end))?;
    Some(AudibleDrop {
        dropped_total_seconds: dropped
            .iter()
            .map(|(start, end)| to_seconds(end.saturating_sub(*start)))
            .sum(),
        window_start_seconds: to_seconds(window_start),
        window_end_seconds: to_seconds(window_end),
        peak_dbfs: linear_to_dbfs(window_rms),
        threshold_dbfs: reference.threshold_dbfs(),
    })
}

/// Transparent-fallback backstop for item 4 of the long-form code-switch fix:
/// scans the *final, already-selected* layout (any mode -- `Off`, `Fixed`,
/// `Energy`, `Vad`, or `Auto`'s winning candidate) for any elided region that
/// still reads as audible against the plan-independent
/// [`AudibilityReference`], and logs it to the daemon log
/// via `stage_timing::log_event` (never the verbose-JSON response body, see
/// the call site's comment). For `Auto` this is expected to never fire --
/// `enforce_coverage_dominance` already disqualifies any candidate with an
/// audible drop -- but `Fixed`/`Energy`/`Vad` reach `plan_longform_slices`
/// without going through candidate scoring, so this is the one place that
/// still catches a drop regardless of which mode produced the plan.
pub(super) fn log_dropped_audible_regions(
    samples: &[f32],
    sample_rate_hz: u32,
    layout: &LongFormPlanningLayout,
) {
    if samples.is_empty() {
        return;
    }
    let (_, dropped) = candidate_kept_and_dropped_ranges(layout, samples.len());
    let to_seconds = |value: usize| value as f32 / sample_rate_hz as f32;
    let dropped_total_seconds: f32 = dropped
        .iter()
        .map(|(start, end)| to_seconds(end.saturating_sub(*start)))
        .sum();
    if dropped_total_seconds <= 0.0 {
        return;
    }
    let reference = layout_audibility_reference(samples, sample_rate_hz, layout);
    // Log the elision summary whether or not any of it reads as audible: the
    // amount dropped and the criterion that cleared it are exactly what a
    // "the transcript is missing half the meeting" report needs, and a plan
    // that drops a lot of audio the guard called silence is the shape worth
    // seeing before it becomes a bug report.
    crate::stage_timing::log_event(
        "core.longform.elided_audio",
        format!(
            "dropped_total_s={dropped_total_seconds:.2} regions={} \
             audio_s={:.2} criterion={AUDIBILITY_CRITERION_LABEL} \
             speech_level_dbfs={:.1} audible_threshold_dbfs={:.1}",
            dropped.len(),
            to_seconds(samples.len()),
            reference.speech_level_dbfs(),
            reference.threshold_dbfs(),
        ),
    );
    for (start, end) in dropped {
        let Some((window_start, window_end, window_rms)) =
            reference.find_audible_window(samples, start, end)
        else {
            continue;
        };
        let start_seconds = to_seconds(start);
        let end_seconds = to_seconds(end);
        let window_start_seconds = to_seconds(window_start);
        let window_end_seconds = to_seconds(window_end);
        let peak_dbfs = linear_to_dbfs(window_rms);
        crate::stage_timing::log_event(
            "core.longform.dropped_audible_region",
            format!(
                "start_s={start_seconds:.2} end_s={end_seconds:.2} \
                 audible_window_s={window_start_seconds:.2}-{window_end_seconds:.2} \
                 peak_dbfs={peak_dbfs:.1} \
                 audible_threshold_dbfs={:.1} criterion={AUDIBILITY_CRITERION_LABEL} \
                 reason=elided_by_slicing_plan_near_recording_speech_level",
                reference.threshold_dbfs(),
            ),
        );
    }
}

/// Coverage-dominance guard: "processed fewer samples" must never beat
/// "covers significantly more" unless the part only the larger plan keeps is,
/// by the recording-relative standard above, genuine silence.
///
/// The standard is deliberately *not* the energy VAD's own silence floor.
/// It was, and that made the guard a closed loop -- the energy-packed
/// candidate elides exactly what falls under that floor, so the guard read
/// its own input back and cleared every energy-packed candidate by
/// construction, while neural-VAD candidates (deciding by a different
/// quantity) were the only ones it could ever disqualify. On a far-field
/// meeting whose speech runs -44..-50 dBFS, entirely below the -38 dBFS
/// floor, that is how a 360s recording lost 168s of content to a plan this
/// guard had approved. See `audibility`'s module docs. Rather
/// than trying to tune `estimate_elision_penalty`'s score contribution high
/// enough to always overcome every other term in `build_auto_plan_candidate`
/// (short/boundary/gap-edge/seam/chunk-count penalties, stability bias, and
/// the marginal-savings/boundary-credit adjustments all interact, so no
/// single scalar penalty can be proven sufficient in every combination), this
/// disqualifies any candidate that drops audible content outright whenever a
/// safe alternative exists -- so the decision is structural, not a matter of
/// getting one weight right. The unconditional `AudioSliceKind::Energy`
/// identity candidate pushed at the top of `plan_auto_slices` always covers
/// the full recording contiguously (see `plan_energy_slices_contiguous`), so
/// there is always at least one safe alternative and this can never empty
/// `candidates`.
pub(super) fn enforce_coverage_dominance(
    candidates: &mut Vec<AutoPlanCandidate>,
    samples: &[f32],
    sample_rate_hz: u32,
) -> Vec<String> {
    let mut provenance = Vec::new();
    if candidates.len() < 2 {
        return provenance;
    }
    let drops: Vec<Option<AudibleDrop>> = candidates
        .iter()
        .map(|candidate| candidate_drops_audible_content(candidate, samples, sample_rate_hz))
        .collect();
    if drops.iter().all(|drop| drop.is_some()) {
        // Every candidate drops something audible (should not happen given
        // the always-present full-coverage energy-identity candidate); keep
        // all of them rather than disqualify every option.
        return provenance;
    }
    let mut index = 0usize;
    candidates.retain(|candidate| {
        let drop = drops[index].as_ref();
        if let Some(drop) = drop {
            provenance.push(format!(
                "core.longform.auto.disqualified:{}:coverage_dominance:drops_audible_content_near_recording_speech_level:dropped_total_s={:.2}:audible_window_s={:.2}-{:.2}:peak_dbfs={:.1}:audible_threshold_dbfs={:.1}",
                auto_candidate_label(candidate),
                drop.dropped_total_seconds,
                drop.window_start_seconds,
                drop.window_end_seconds,
                drop.peak_dbfs,
                drop.threshold_dbfs,
            ));
        }
        index += 1;
        drop.is_none()
    });
    provenance
}

pub(super) fn apply_marginal_packed_penalties(
    candidates: &mut [AutoPlanCandidate],
    total_samples: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Vec<String> {
    let mut provenance = Vec::new();
    if candidates.len() < 2 {
        return provenance;
    }
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let marginal_savings_threshold = (total_samples / 20).max(chunk_samples / 8);
    let identity_by_kind: Vec<(
        AudioSliceKind,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        u128,
    )> = candidates
        .iter()
        .filter(|candidate| !layout_uses_packed_timeline(&candidate.layout))
        .map(|candidate| {
            (
                candidate.kind,
                candidate.processed_samples,
                candidate.layout.slices.len(),
                candidate.boundary_penalty,
                candidate.elision_penalty,
                candidate.gap_edge_penalty,
                candidate.seam_penalty,
                candidate.score,
            )
        })
        .collect();
    for candidate in candidates.iter_mut() {
        if !layout_uses_packed_timeline(&candidate.layout) {
            continue;
        }
        let packed_chunks = candidate.layout.slices.len();
        let packed_processed = candidate.processed_samples;
        let penalty = identity_by_kind.iter().find_map(
            |(
                kind,
                identity_processed,
                identity_chunks,
                identity_boundary_penalty,
                identity_elision_penalty,
                identity_gap_edge_penalty,
                identity_seam_penalty,
                identity_score,
            )| {
                let savings = identity_processed.saturating_sub(packed_processed);
                let extra_chunk_count = packed_chunks.saturating_sub(*identity_chunks);
                let savings_threshold = if extra_chunk_count == 0 {
                    marginal_savings_threshold
                } else {
                    marginal_savings_threshold
                        .saturating_add(chunk_samples.saturating_mul(extra_chunk_count))
                };
                if *kind == candidate.kind
                    && *identity_chunks <= packed_chunks
                    && *identity_boundary_penalty <= candidate.boundary_penalty
                    && *identity_elision_penalty <= candidate.elision_penalty
                    && *identity_gap_edge_penalty <= candidate.gap_edge_penalty
                    && *identity_seam_penalty <= candidate.seam_penalty
                    && *identity_processed > packed_processed
                    && savings < savings_threshold
                {
                    Some((
                        identity_score
                            .saturating_sub(candidate.score)
                            .saturating_add(1),
                        *identity_chunks,
                        savings_threshold,
                    ))
                } else {
                    None
                }
            },
        );
        if let Some((penalty, identity_chunks, savings_threshold)) = penalty {
            candidate.contextual_penalty = candidate.contextual_penalty.saturating_add(penalty);
            candidate.score = candidate.score.saturating_add(penalty);
            provenance.push(format!(
                "core.longform.auto.penalized:{}:identity_chunks={}:packed_chunks={}:penalty={}:threshold={}",
                auto_candidate_label(candidate),
                identity_chunks,
                packed_chunks,
                penalty,
                savings_threshold,
            ));
        }
    }
    provenance
}

pub(super) fn apply_marginal_vad_penalties(
    candidates: &mut [AutoPlanCandidate],
    total_samples: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Vec<String> {
    let mut provenance = Vec::new();
    if candidates.len() < 2 {
        return provenance;
    }
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let marginal_savings_threshold = (total_samples / 40).max(chunk_samples / 10);
    let energy_by_timeline: Vec<(bool, usize, usize, usize, usize, usize, usize, usize, u128)> =
        candidates
            .iter()
            .filter(|candidate| candidate.kind == AudioSliceKind::Energy)
            .map(|candidate| {
                (
                    layout_uses_packed_timeline(&candidate.layout),
                    candidate.processed_samples,
                    candidate.layout.slices.len(),
                    candidate.short_slice_penalty,
                    candidate.boundary_penalty,
                    candidate.elision_penalty,
                    candidate.gap_edge_penalty,
                    candidate.seam_penalty,
                    candidate.score,
                )
            })
            .collect();
    for candidate in candidates.iter_mut() {
        if candidate.kind != AudioSliceKind::Vad {
            continue;
        }
        let packed = layout_uses_packed_timeline(&candidate.layout);
        let penalty = energy_by_timeline.iter().find_map(
            |(
                energy_packed,
                energy_processed,
                energy_chunks,
                energy_short_penalty,
                energy_boundary_penalty,
                energy_elision_penalty,
                energy_gap_edge_penalty,
                energy_seam_penalty,
                energy_score,
            )| {
                let savings = energy_processed.saturating_sub(candidate.processed_samples);
                if *energy_packed == packed
                    && *energy_chunks == candidate.layout.slices.len()
                    && *energy_short_penalty <= candidate.short_slice_penalty
                    && *energy_boundary_penalty <= candidate.boundary_penalty
                    && *energy_elision_penalty <= candidate.elision_penalty
                    && *energy_gap_edge_penalty <= candidate.gap_edge_penalty
                    && *energy_seam_penalty <= candidate.seam_penalty
                    && *energy_processed > candidate.processed_samples
                    && savings < marginal_savings_threshold
                {
                    Some(
                        energy_score
                            .saturating_sub(candidate.score)
                            .saturating_add(1),
                    )
                } else {
                    None
                }
            },
        );
        if let Some(penalty) = penalty {
            candidate.contextual_penalty = candidate.contextual_penalty.saturating_add(penalty);
            candidate.score = candidate.score.saturating_add(penalty);
            provenance.push(format!(
                "core.longform.auto.penalized:{}:marginal_vad_savings_below_threshold:same_chunks={}:penalty={}:threshold={}",
                auto_candidate_label(candidate),
                candidate.layout.slices.len(),
                penalty,
                marginal_savings_threshold,
            ));
        }
    }
    provenance
}

pub(super) fn apply_material_vad_boundary_credits(
    candidates: &mut [AutoPlanCandidate],
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Vec<String> {
    let mut provenance = Vec::new();
    if candidates.len() < 2 {
        return provenance;
    }
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let boundary_gain_threshold = (chunk_samples / 1920).max((sample_rate_hz as usize) / 80);
    let energy_by_timeline: Vec<(bool, usize, usize, usize, usize, usize)> = candidates
        .iter()
        .filter(|candidate| candidate.kind == AudioSliceKind::Energy)
        .map(|candidate| {
            (
                layout_uses_packed_timeline(&candidate.layout),
                candidate.layout.slices.len(),
                candidate.boundary_penalty,
                candidate.gap_edge_penalty,
                candidate.short_slice_penalty,
                candidate.seam_penalty,
            )
        })
        .collect();
    for candidate in candidates.iter_mut() {
        if candidate.kind != AudioSliceKind::Vad {
            continue;
        }
        let packed = layout_uses_packed_timeline(&candidate.layout);
        let chunk_count = candidate.layout.slices.len();
        let candidate_boundary_cost = candidate
            .boundary_penalty
            .saturating_add(candidate.gap_edge_penalty);
        let credit = energy_by_timeline
            .iter()
            .filter_map(
                |(
                    energy_packed,
                    energy_chunk_count,
                    energy_boundary_penalty,
                    energy_gap_edge_penalty,
                    energy_short_penalty,
                    energy_seam_penalty,
                )| {
                    if *energy_packed != packed || *energy_chunk_count != chunk_count {
                        return None;
                    }
                    let energy_boundary_cost =
                        energy_boundary_penalty.saturating_add(*energy_gap_edge_penalty);
                    let boundary_gain =
                        energy_boundary_cost.saturating_sub(candidate_boundary_cost);
                    let topology_overhead = candidate
                        .short_slice_penalty
                        .saturating_sub(*energy_short_penalty)
                        .saturating_add(
                            candidate.seam_penalty.saturating_sub(*energy_seam_penalty),
                        );
                    let net_quality_gain = boundary_gain.saturating_sub(topology_overhead);
                    if net_quality_gain < boundary_gain_threshold {
                        return None;
                    }
                    Some(net_quality_gain.saturating_sub(boundary_gain_threshold / 2) as u128)
                },
            )
            .max();
        if let Some(credit) = credit
            && credit > 0
        {
            candidate.contextual_credit = candidate.contextual_credit.saturating_add(credit);
            candidate.score = candidate.score.saturating_sub(credit);
            provenance.push(format!(
                "core.longform.auto.rewarded:{}:material_boundary_gain:same_chunks={}:credit={}:threshold={}",
                auto_candidate_label(candidate),
                chunk_count,
                credit,
                boundary_gain_threshold,
            ));
        }
    }
    provenance
}

pub(super) fn compare_auto_plan_candidates(
    left: &AutoPlanCandidate,
    right: &AutoPlanCandidate,
) -> std::cmp::Ordering {
    left.score
        .cmp(&right.score)
        .then_with(|| left.processed_samples.cmp(&right.processed_samples))
        .then_with(|| left.short_slice_penalty.cmp(&right.short_slice_penalty))
        .then_with(|| left.layout.slices.len().cmp(&right.layout.slices.len()))
        .then_with(|| auto_plan_kind_rank(left.kind).cmp(&auto_plan_kind_rank(right.kind)))
}

pub(super) fn auto_plan_kind_rank(kind: AudioSliceKind) -> u8 {
    match kind {
        AudioSliceKind::Energy => 0,
        AudioSliceKind::Vad => 1,
        AudioSliceKind::Fixed => 2,
        AudioSliceKind::Full => 3,
    }
}

pub(super) fn estimate_layout_processed_samples(
    layout: &LongFormPlanningLayout,
    total_samples: usize,
    sample_rate_hz: u32,
    padding_seconds: f32,
    max_chunk_seconds: f32,
) -> usize {
    if let Some(packed) = layout.packed_audio_plan.as_ref() {
        let sliced_samples: usize = layout.slices.iter().map(AudioSlice::duration_samples).sum();
        return sliced_samples.max(packed.processed_samples);
    }
    let mut estimated = layout.slices.clone();
    apply_padding(
        &mut estimated,
        total_samples,
        sample_rate_hz,
        padding_seconds,
        max_chunk_seconds,
    );
    estimated.iter().map(AudioSlice::duration_samples).sum()
}

pub(super) fn plan_auto_slices(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    vad_provider: Option<&dyn LongFormVadProvider>,
    canceled: &dyn Fn() -> bool,
) -> Result<LongFormPlanningLayout, LongFormSliceError> {
    check_planning_canceled(canceled)?;
    let total_samples = samples.len();
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz);
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz);
    if total_samples <= chunk_samples.min(max_chunk_samples) {
        return Ok(layout_from_identity_slices(vec![full_slice(total_samples)]));
    }

    let mut candidates = Vec::with_capacity(3);
    candidates.push(build_auto_plan_candidate(
        AudioSliceKind::Energy,
        layout_from_identity_slices(plan_energy_slices(samples, sample_rate_hz, options)),
        samples,
        total_samples,
        sample_rate_hz,
        options,
    ));
    check_planning_canceled(canceled)?;
    if let Some(packed_energy_layout) =
        plan_packed_energy_layout(samples, sample_rate_hz, options, canceled)?
    {
        candidates.push(build_auto_plan_candidate(
            AudioSliceKind::Energy,
            packed_energy_layout,
            samples,
            total_samples,
            sample_rate_hz,
            options,
        ));
    }
    check_planning_canceled(canceled)?;

    let fixed_slices = plan_fixed_slices(total_samples, sample_rate_hz, options);
    if !fixed_slices.is_empty() {
        candidates.push(build_auto_plan_candidate(
            AudioSliceKind::Fixed,
            layout_from_identity_slices(fixed_slices),
            samples,
            total_samples,
            sample_rate_hz,
            options,
        ));
    }
    check_planning_canceled(canceled)?;

    if let Some(provider) = vad_provider
        && provider.provider_kind() != LongFormVadProviderKind::EnergyLike
    {
        let vad_spans = provider
            .compute_speech_slices_cancellable(samples, sample_rate_hz, options, canceled)
            .map_err(map_vad_provider_error)?;
        check_planning_canceled(canceled)?;
        if let Some(packed_vad_layout) = plan_packed_layout_from_speech_spans(
            samples,
            sample_rate_hz,
            options,
            AudioSliceKind::Vad,
            vad_spans.clone(),
        ) {
            candidates.push(build_auto_plan_candidate(
                AudioSliceKind::Vad,
                packed_vad_layout,
                samples,
                total_samples,
                sample_rate_hz,
                options,
            ));
        }
        let vad_slices =
            plan_vad_slices_from_speech_spans(samples, sample_rate_hz, options, vad_spans);
        if !vad_slices.is_empty() {
            candidates.push(build_auto_plan_candidate(
                AudioSliceKind::Vad,
                layout_from_identity_slices(vad_slices),
                samples,
                total_samples,
                sample_rate_hz,
                options,
            ));
        }
    }

    check_planning_canceled(canceled)?;
    prune_dominated_vad_candidates(&mut candidates);
    let mut selection_provenance =
        enforce_coverage_dominance(&mut candidates, samples, sample_rate_hz);
    selection_provenance.extend(apply_marginal_packed_penalties(
        &mut candidates,
        total_samples,
        sample_rate_hz,
        options,
    ));
    selection_provenance.extend(apply_marginal_vad_penalties(
        &mut candidates,
        total_samples,
        sample_rate_hz,
        options,
    ));
    selection_provenance.extend(apply_material_vad_boundary_credits(
        &mut candidates,
        sample_rate_hz,
        options,
    ));
    candidates.sort_by(compare_auto_plan_candidates);
    selection_provenance.extend(auto_selection_provenance(&candidates));
    check_planning_canceled(canceled)?;
    let mut selected = candidates
        .into_iter()
        .next()
        .expect("auto planner always builds at least the energy candidate");
    selected.layout.selection_provenance = selection_provenance;
    Ok(selected.layout)
}

pub(super) fn estimate_short_slice_penalty(
    slices: &[AudioSlice],
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> usize {
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let min_desired = chunk_samples
        .saturating_div(2)
        .max(seconds_to_samples(options.min_chunk_seconds, sample_rate_hz).saturating_mul(2));
    slices
        .iter()
        .map(|slice| min_desired.saturating_sub(slice.content_duration_samples().min(min_desired)))
        .sum()
}

pub(super) fn estimate_boundary_penalty(
    samples: &[f32],
    layout: &LongFormPlanningLayout,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> usize {
    if layout.slices.len() <= 1 || samples.is_empty() {
        return 0;
    }
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let window_samples = seconds_to_samples(0.20, sample_rate_hz)
        .max(seconds_to_samples(
            options.overlap_seconds.min(0.20),
            sample_rate_hz,
        ))
        .max(1);
    let per_boundary_scale = (chunk_samples / 8).max(window_samples);
    layout
        .slices
        .iter()
        .take(layout.slices.len().saturating_sub(1))
        .map(|slice| {
            let processed_seconds = slice.content_end_sample as f32 / sample_rate_hz as f32;
            let original_seconds = layout
                .timeline
                .map_processed_to_original_seconds(processed_seconds);
            let boundary_sample =
                (original_seconds * sample_rate_hz as f32).round().max(0.0) as usize;
            let half_window = window_samples / 2;
            let start = boundary_sample
                .saturating_sub(half_window)
                .min(samples.len());
            let end = (boundary_sample + half_window).min(samples.len());
            if end <= start {
                return 0usize;
            }
            let boundary_rms = rms(&samples[start..end]);
            (boundary_rms * per_boundary_scale as f32).round() as usize
        })
        .sum()
}

/// Charges a candidate for any elided (dropped) audio that reads as audible
/// against the plan's [`AudibilityReference`] (a *validation* judgement, so
/// it must not use the VAD's own silence floor -- see
/// `layout_audibility_reference`) -- an interior gap between two kept spans, but also
/// the audio elided before the first kept span and after the last one. The
/// head/tail cases used to be free: a packed plan that simply truncated the
/// front or back of the recording never paid for it, so a plan that dropped a
/// whole quieter trailing utterance could out-score a plan that kept the full
/// recording just because "fewer samples processed" is cheaper by
/// construction. Scoring head/tail elision identically to an interior gap
/// closes that loophole (see the long-form code-switch investigation: the
/// English tail was elided *after* the last kept span, so the old
/// `windows(2)`-only pass never charged for it at all).
pub(super) fn estimate_elision_penalty(
    samples: &[f32],
    layout: &LongFormPlanningLayout,
    reference: &AudibilityReference,
) -> usize {
    let Some(plan) = layout.packed_audio_plan.as_ref() else {
        return 0;
    };
    if samples.is_empty() || plan.spans.is_empty() {
        return 0;
    }
    let elided_region_penalty = |gap_start: usize, gap_end: usize| -> usize {
        let gap_start = gap_start.min(samples.len());
        let gap_end = gap_end.min(samples.len());
        if gap_end <= gap_start {
            return 0;
        }
        let gap_rms = rms(&samples[gap_start..gap_end]);
        if !reference.is_audible(gap_rms) {
            return 0;
        }
        let gap_len = gap_end.saturating_sub(gap_start);
        (reference.excess_ratio(gap_rms) * gap_len as f32).round() as usize
    };
    let head_penalty = elided_region_penalty(0, plan.spans[0].start_sample);
    let tail_penalty =
        elided_region_penalty(plan.spans[plan.spans.len() - 1].end_sample, samples.len());
    let interior_penalty: usize = plan
        .spans
        .windows(2)
        .map(|window| elided_region_penalty(window[0].end_sample, window[1].start_sample))
        .sum();
    head_penalty
        .saturating_add(tail_penalty)
        .saturating_add(interior_penalty)
}

/// Charges a candidate for cutting a kept span at a moment where the audio on
/// the other side of the seam is still live -- also a *validation* judgement,
/// measured against the plan-independent [`AudibilityReference`] rather than
/// the VAD's own silence floor (see `layout_audibility_reference`).
pub(super) fn estimate_gap_edge_penalty(
    samples: &[f32],
    layout: &LongFormPlanningLayout,
    sample_rate_hz: u32,
    options: &LongFormOptions,
    reference: &AudibilityReference,
) -> usize {
    let Some(plan) = layout.packed_audio_plan.as_ref() else {
        return 0;
    };
    if plan.spans.len() < 2 || samples.is_empty() {
        return 0;
    }
    let edge_window = seconds_to_samples(0.15, sample_rate_hz).max(1);
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let per_edge_scale = (chunk_samples / 16).max(edge_window);
    plan.spans
        .windows(2)
        .map(|window| {
            let gap_start = window[0].end_sample.min(samples.len());
            let gap_end = window[1].start_sample.min(samples.len());
            if gap_end <= gap_start {
                return 0usize;
            }
            let gap_len = gap_end.saturating_sub(gap_start);
            let edge_len = edge_window.min(gap_len.max(1) / 2).max(1);
            let left_end = (gap_start + edge_len).min(samples.len());
            let right_start = gap_end.saturating_sub(edge_len).min(samples.len());
            if left_end <= gap_start || gap_end <= right_start {
                return 0usize;
            }
            let left_excess = reference.excess_ratio(rms(&samples[gap_start..left_end]));
            let right_excess = reference.excess_ratio(rms(&samples[right_start..gap_end]));
            ((left_excess + right_excess) * per_edge_scale as f32).round() as usize
        })
        .sum()
}

pub(super) fn estimate_seam_penalty(
    layout: &LongFormPlanningLayout,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> usize {
    let Some(plan) = layout.packed_audio_plan.as_ref() else {
        return 0;
    };
    let seam_count = plan.spans.len().saturating_sub(layout.slices.len());
    if seam_count == 0 {
        return 0;
    }
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let per_seam_penalty = (chunk_samples / 48)
        .max(plan.seam_samples)
        .max(seconds_to_samples(0.10, sample_rate_hz));
    seam_count.saturating_mul(per_seam_penalty)
}
