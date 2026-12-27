use thiserror::Error;

use super::audibility::{AUDIBILITY_CRITERION_LABEL, AudibilityReference, linear_to_dbfs};
use super::duration::executor_window_limit_samples_checked;
use super::options::{LongFormMode, LongFormOptions};
use super::timeline::{TimelineAnchor, TimelineMap};
use super::vad::EnergyLongFormVadProvider;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioSliceKind {
    Full,
    Fixed,
    Energy,
    Vad,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AudioSlice {
    pub index: usize,
    pub kind: AudioSliceKind,
    pub start_sample: usize,
    pub end_sample: usize,
    pub content_start_sample: usize,
    pub content_end_sample: usize,
}

impl AudioSlice {
    pub fn duration_samples(&self) -> usize {
        self.end_sample.saturating_sub(self.start_sample)
    }

    pub fn content_duration_samples(&self) -> usize {
        self.content_end_sample
            .saturating_sub(self.content_start_sample)
    }
}

/// Emitted window end: never past the executor ceiling or the timeline.
fn executor_window_end(
    start: usize,
    soft_end: usize,
    timeline_end: usize,
    max_samples: usize,
) -> usize {
    let hard_end = start.saturating_add(max_samples).min(timeline_end);
    soft_end.min(hard_end)
}

fn advance_window_start(start: usize, end: usize, overlap_samples: usize) -> usize {
    let next = end.saturating_sub(overlap_samples);
    if next <= start { end } else { next }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LongFormVadSlice {
    pub start_sample: usize,
    pub end_sample: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LongFormVadProviderKind {
    Custom,
    EnergyLike,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LongFormVadProviderError {
    #[error("longform VAD provider was canceled")]
    Canceled,
    #[error("{reason}")]
    Failed { reason: String },
}

pub trait LongFormVadProvider: Send + Sync {
    fn provider_kind(&self) -> LongFormVadProviderKind {
        LongFormVadProviderKind::Custom
    }

    fn compute_speech_slices(
        &self,
        samples: &[f32],
        sample_rate_hz: u32,
        options: &LongFormOptions,
    ) -> Result<Vec<LongFormVadSlice>, String>;

    /// Cancellation-aware form used by request-owned long-form planning.
    ///
    /// Providers with bounded internal work should override this method and
    /// poll `canceled` between those work units. The default preserves source
    /// compatibility for third-party providers while still stopping before or
    /// immediately after an otherwise indivisible provider call.
    fn compute_speech_slices_cancellable(
        &self,
        samples: &[f32],
        sample_rate_hz: u32,
        options: &LongFormOptions,
        canceled: &dyn Fn() -> bool,
    ) -> Result<Vec<LongFormVadSlice>, LongFormVadProviderError> {
        if canceled() {
            return Err(LongFormVadProviderError::Canceled);
        }
        let slices = self
            .compute_speech_slices(samples, sample_rate_hz, options)
            .map_err(|reason| LongFormVadProviderError::Failed { reason })?;
        if canceled() {
            Err(LongFormVadProviderError::Canceled)
        } else {
            Ok(slices)
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LongFormSliceStats {
    pub chunk_count: usize,
    pub skipped_silent_chunks: usize,
    pub duplicate_merge_count: usize,
    pub provenance: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LongFormBenchmarkMetadata {
    pub chunk_count: usize,
    pub skipped_silent_chunks: usize,
    pub duplicate_merge_count: usize,
    pub provenance: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LongFormSlicePlan {
    pub sample_rate_hz: u32,
    pub total_samples: usize,
    pub slices: Vec<AudioSlice>,
    pub processed_audio: Option<Vec<f32>>,
    pub timeline: TimelineMap,
    pub stats: LongFormSliceStats,
}

#[derive(Debug, Clone, PartialEq)]
struct LongFormPlanningLayout {
    slices: Vec<AudioSlice>,
    processed_audio: Option<Vec<f32>>,
    packed_audio_plan: Option<PackedAudioMaterializationPlan>,
    timeline: TimelineMap,
    selection_provenance: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PackedAudioMaterializationPlan {
    spans: Vec<LongFormVadSlice>,
    seam_samples: usize,
    processed_samples: usize,
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum LongFormSliceError {
    #[error("longform slice planning was canceled")]
    Canceled,
    #[error("longform sample_rate_hz must be > 0")]
    InvalidSampleRate,
    #[error("longform options are invalid: {reason}")]
    InvalidOptions { reason: String },
    #[error("longform mode 'vad' requested but no VAD provider is configured")]
    VadUnavailable,
    #[error("longform VAD provider failed: {reason}")]
    VadFailed { reason: String },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum LongFormSlicePlanningError<E> {
    Planning(LongFormSliceError),
    PackedAudioAdmission(E),
}

impl<E> From<LongFormSliceError> for LongFormSlicePlanningError<E> {
    fn from(error: LongFormSliceError) -> Self {
        Self::Planning(error)
    }
}

pub fn plan_longform_slices(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    vad_provider: Option<&dyn LongFormVadProvider>,
) -> Result<LongFormSlicePlan, LongFormSliceError> {
    match plan_longform_slices_with_materialization_gate(
        samples,
        sample_rate_hz,
        options,
        vad_provider,
        &|| false,
        |_| Ok::<(), std::convert::Infallible>(()),
    ) {
        Ok(plan) => Ok(plan),
        Err(LongFormSlicePlanningError::Planning(error)) => Err(error),
        Err(LongFormSlicePlanningError::PackedAudioAdmission(never)) => match never {},
    }
}

/// Plans long-form slices and calls `admit_packed_samples` before allocating a
/// packed PCM timeline. The public planner uses an infallible gate; native
/// execution supplies its memory admission check so a known-impossible packed
/// request is rejected before the second recording-sized allocation exists.
pub(crate) fn plan_longform_slices_with_materialization_gate<E>(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    vad_provider: Option<&dyn LongFormVadProvider>,
    canceled: &dyn Fn() -> bool,
    admit_packed_samples: impl FnOnce(usize) -> Result<(), E>,
) -> Result<LongFormSlicePlan, LongFormSlicePlanningError<E>> {
    check_planning_canceled(canceled)?;
    let rate =
        std::num::NonZeroU32::new(sample_rate_hz).ok_or(LongFormSliceError::InvalidSampleRate)?;
    options
        .validate_for_rate(rate)
        .map_err(|error| LongFormSliceError::InvalidOptions {
            reason: error.to_string(),
        })
        .map_err(LongFormSlicePlanningError::Planning)?;
    check_planning_canceled(canceled)?;
    if samples.is_empty() {
        return Ok(LongFormSlicePlan {
            sample_rate_hz,
            total_samples: 0,
            slices: Vec::new(),
            processed_audio: None,
            timeline: TimelineMap::identity(),
            stats: LongFormSliceStats::default(),
        });
    }
    let total_samples = samples.len();
    let mut layout = match options.mode {
        LongFormMode::Off => layout_from_identity_slices(vec![full_slice(total_samples)]),
        LongFormMode::Fixed => {
            layout_from_identity_slices(plan_fixed_slices(total_samples, sample_rate_hz, options))
        }
        LongFormMode::Energy => {
            layout_from_identity_slices(plan_energy_slices(samples, sample_rate_hz, options))
        }
        LongFormMode::Vad => layout_from_identity_slices(plan_vad_slices(
            samples,
            sample_rate_hz,
            options,
            vad_provider,
            canceled,
        )?),
        LongFormMode::Auto => {
            plan_auto_slices(samples, sample_rate_hz, options, vad_provider, canceled)?
        }
    };
    check_planning_canceled(canceled)?;
    // Transparent fallback: for `Auto` this should never fire in practice
    // (`enforce_coverage_dominance` disqualifies any auto-planner candidate
    // that drops audible content whenever a full-coverage alternative
    // exists, and one always does), but `Fixed`/`Energy`/`Vad` reach this
    // point without going through candidate scoring at all, and a future
    // change to any mode could reintroduce a drop. Rather than staying
    // silent, log the interval and reason to the daemon log (never the
    // verbose-JSON response body -- adding a wire field for this is a
    // deliberate non-goal this round, to avoid growing the surface client
    // bindings have to track) so a dropped-audio regression is observable in
    // `daemon.log` instead of only showing up as missing transcript text.
    log_dropped_audible_regions(samples, sample_rate_hz, &layout);
    check_planning_canceled(canceled)?;
    if layout.processed_audio.is_none() {
        if let Some(materialization_plan) = layout.packed_audio_plan.take() {
            check_planning_canceled(canceled)?;
            admit_packed_samples(materialization_plan.processed_samples)
                .map_err(LongFormSlicePlanningError::PackedAudioAdmission)?;
            check_planning_canceled(canceled)?;
            layout.processed_audio = Some(materialize_packed_audio(
                samples,
                &materialization_plan,
                canceled,
            )?);
        } else {
            apply_padding(
                &mut layout.slices,
                total_samples,
                sample_rate_hz,
                options.padding_seconds,
                options.max_chunk_seconds,
            );
        }
    }
    let stats = LongFormSliceStats {
        chunk_count: layout.slices.len(),
        skipped_silent_chunks: 0,
        duplicate_merge_count: 0,
        provenance: layout.selection_provenance.clone(),
    };
    Ok(LongFormSlicePlan {
        sample_rate_hz,
        total_samples,
        slices: layout.slices,
        processed_audio: layout.processed_audio,
        timeline: layout.timeline,
        stats,
    })
}

fn check_planning_canceled(canceled: &dyn Fn() -> bool) -> Result<(), LongFormSliceError> {
    if canceled() {
        Err(LongFormSliceError::Canceled)
    } else {
        Ok(())
    }
}

fn map_vad_provider_error(error: LongFormVadProviderError) -> LongFormSliceError {
    match error {
        LongFormVadProviderError::Canceled => LongFormSliceError::Canceled,
        LongFormVadProviderError::Failed { reason } => LongFormSliceError::VadFailed { reason },
    }
}

fn layout_from_identity_slices(slices: Vec<AudioSlice>) -> LongFormPlanningLayout {
    LongFormPlanningLayout {
        slices,
        processed_audio: None,
        packed_audio_plan: None,
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    }
}

fn layout_uses_packed_timeline(layout: &LongFormPlanningLayout) -> bool {
    layout.processed_audio.is_some() || layout.packed_audio_plan.is_some()
}

fn materialize_packed_audio(
    samples: &[f32],
    plan: &PackedAudioMaterializationPlan,
    canceled: &dyn Fn() -> bool,
) -> Result<Vec<f32>, LongFormSliceError> {
    let mut processed_audio = Vec::with_capacity(plan.processed_samples);
    for (index, span) in plan.spans.iter().enumerate() {
        check_planning_canceled(canceled)?;
        if index > 0 {
            processed_audio.resize(processed_audio.len() + plan.seam_samples, 0.0);
        }
        processed_audio.extend_from_slice(&samples[span.start_sample..span.end_sample]);
    }
    check_planning_canceled(canceled)?;
    Ok(processed_audio)
}

fn full_slice(total_samples: usize) -> AudioSlice {
    AudioSlice {
        index: 0,
        kind: AudioSliceKind::Full,
        start_sample: 0,
        end_sample: total_samples,
        content_start_sample: 0,
        content_end_sample: total_samples,
    }
}

fn plan_fixed_slices(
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
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz).max(1);
    let mut start = 0usize;
    let mut slices: Vec<AudioSlice> = Vec::new();
    while start < total_samples {
        let soft_end = (start + chunk_samples).min(total_samples);
        let end = executor_window_end(start, soft_end, total_samples, max_chunk_samples);
        if end <= start {
            break;
        }
        if end.saturating_sub(start) < min_chunk_samples
            && let Some(last) = slices.last()
            && total_samples.saturating_sub(last.content_start_sample) <= max_chunk_samples
        {
            let last = slices.last_mut().expect("checked Some above");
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

fn plan_auto_slices(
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
    Ok(candidates
        .into_iter()
        .next()
        .map(|mut candidate| {
            candidate.layout.selection_provenance = selection_provenance;
            candidate.layout
        })
        .unwrap_or_else(|| layout_from_identity_slices(vec![full_slice(total_samples)])))
}

fn plan_energy_slices(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Vec<AudioSlice> {
    plan_energy_slices_contiguous(samples, 0, sample_rate_hz, options)
}

fn plan_packed_energy_layout(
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

fn plan_packed_layout_from_speech_spans(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    kind: AudioSliceKind,
    speech_spans: Vec<LongFormVadSlice>,
) -> Option<LongFormPlanningLayout> {
    if speech_spans.len() < 2 {
        return None;
    }
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz).max(1);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz).max(1);
    let gap_bridge_samples = seconds_to_samples(vad_coalesce_gap_seconds(options), sample_rate_hz);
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
        processed_audio: None,
        packed_audio_plan: Some(processed_audio),
        timeline,
        selection_provenance: Vec::new(),
    })
}

fn plan_energy_slices_contiguous(
    samples: &[f32],
    start_offset: usize,
    sample_rate_hz: u32,
    options: &LongFormOptions,
) -> Vec<AudioSlice> {
    let mut slices = Vec::new();
    extend_energy_slices_for_span(
        &mut slices,
        samples,
        start_offset,
        start_offset + samples.len(),
        sample_rate_hz,
        options,
    );
    slices
}

fn extend_energy_slices_for_span(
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
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz);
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
        start = end.saturating_sub(overlap_samples);
        if let Some(last) = slices.last()
            && start <= last.content_start_sample
        {
            start = last.content_end_sample;
        }
    }
}

fn plan_vad_slices(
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

fn plan_vad_slices_from_speech_spans(
    samples: &[f32],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    vad_slices: Vec<LongFormVadSlice>,
) -> Vec<AudioSlice> {
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    let gap_bridge_samples = seconds_to_samples(vad_coalesce_gap_seconds(options), sample_rate_hz);
    // Bridge short breath gaps into continuous-speech regions up to the ceiling,
    // then let the silence-aware force-cut below place chunk boundaries at true
    // low-energy frames. Capping coalescing at `chunk_seconds` (as before) would
    // instead stop a region at whatever raw VAD span end happened to fit under
    // 30s -- a boundary the neural VAD routinely draws mid-word on a quiet
    // fricative, which is then lost between adjacent regions.
    let coalesced_slices = coalesce_vad_slices(
        vad_slices,
        max_chunk_samples.max(1),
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
fn extend_vad_slices_for_span(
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
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz).max(1);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    let search_samples = seconds_to_samples(options.energy_split_search_seconds, sample_rate_hz);
    let base_overlap_samples = seconds_to_samples(options.overlap_seconds, sample_rate_hz);
    let forced_overlap_samples = forced_cut_overlap_samples(options, sample_rate_hz, chunk_samples);
    let silence_threshold_linear = 10.0_f32.powf(options.energy_silence_threshold_db / 20.0);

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
        start = split.saturating_sub(overlap);
        if let Some(last) = slices.last()
            && start <= last.content_start_sample
        {
            start = last.content_end_sample;
        }
    }
}

fn vad_slice(index: usize, start_sample: usize, end_sample: usize) -> AudioSlice {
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
fn choose_forced_cut(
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
fn forced_cut_overlap_samples(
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

fn coalesce_vad_slices(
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

#[derive(Debug)]
struct AutoPlanCandidate {
    kind: AudioSliceKind,
    score: u128,
    processed_samples: usize,
    short_slice_penalty: usize,
    boundary_penalty: usize,
    elision_penalty: usize,
    gap_edge_penalty: usize,
    seam_penalty: usize,
    extra_chunk_penalty: u128,
    stability_bias: u128,
    contextual_credit: u128,
    contextual_penalty: u128,
    layout: LongFormPlanningLayout,
}

fn auto_candidate_timeline_kind(candidate: &AutoPlanCandidate) -> &'static str {
    if layout_uses_packed_timeline(&candidate.layout) {
        "packed"
    } else {
        "identity"
    }
}

fn auto_candidate_label(candidate: &AutoPlanCandidate) -> String {
    let kind = match candidate.kind {
        AudioSliceKind::Full => "full",
        AudioSliceKind::Fixed => "fixed",
        AudioSliceKind::Energy => "energy",
        AudioSliceKind::Vad => "vad",
    };
    format!("{kind}-{}", auto_candidate_timeline_kind(candidate))
}

fn auto_selection_provenance(candidates: &[AutoPlanCandidate]) -> Vec<String> {
    let mut provenance = Vec::with_capacity(candidates.len().min(4) + 1);
    if let Some(selected) = candidates.first() {
        provenance.push(format!(
            "core.longform.auto.selected:{}:score={}:processed_samples={}:chunks={}:short_penalty={}:boundary_penalty={}:elision_penalty={}:gap_edge_penalty={}:seam_penalty={}:chunk_penalty={}:stability_bias={}:contextual_credit={}:contextual_penalty={}",
            auto_candidate_label(selected),
            selected.score,
            selected.processed_samples,
            selected.layout.slices.len(),
            selected.short_slice_penalty,
            selected.boundary_penalty,
            selected.elision_penalty,
            selected.gap_edge_penalty,
            selected.seam_penalty,
            selected.extra_chunk_penalty,
            selected.stability_bias,
            selected.contextual_credit,
            selected.contextual_penalty,
        ));
    }
    for (index, candidate) in candidates.iter().take(3).enumerate() {
        provenance.push(format!(
            "core.longform.auto.candidate[{index}]:{}:score={}:processed_samples={}:chunks={}:short_penalty={}:boundary_penalty={}:elision_penalty={}:gap_edge_penalty={}:seam_penalty={}:chunk_penalty={}:stability_bias={}:contextual_credit={}:contextual_penalty={}",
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
        ));
    }
    provenance
}

fn build_auto_plan_candidate(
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

fn prune_dominated_vad_candidates(candidates: &mut Vec<AutoPlanCandidate>) {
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
fn candidate_kept_and_dropped_ranges(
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
fn layout_audibility_reference(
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
struct AudibleDrop {
    dropped_total_seconds: f32,
    window_start_seconds: f32,
    window_end_seconds: f32,
    peak_dbfs: f32,
    threshold_dbfs: f32,
}

/// `Some` if this candidate's plan drops (elides, or in the identity-layout
/// case simply never slices) a region whose windowed RMS is close enough to
/// this recording's own speech level to be possible speech.
fn candidate_drops_audible_content(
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
fn log_dropped_audible_regions(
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
fn enforce_coverage_dominance(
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

fn apply_marginal_packed_penalties(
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

fn apply_marginal_vad_penalties(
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

fn apply_material_vad_boundary_credits(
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

fn compare_auto_plan_candidates(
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

fn auto_plan_kind_rank(kind: AudioSliceKind) -> u8 {
    match kind {
        AudioSliceKind::Energy => 0,
        AudioSliceKind::Vad => 1,
        AudioSliceKind::Fixed => 2,
        AudioSliceKind::Full => 3,
    }
}

fn estimate_layout_processed_samples(
    layout: &LongFormPlanningLayout,
    total_samples: usize,
    sample_rate_hz: u32,
    padding_seconds: f32,
    max_chunk_seconds: f32,
) -> usize {
    if let Some(processed_audio) = layout.processed_audio.as_ref() {
        return processed_audio.len();
    }
    if let Some(processed_audio) = layout.packed_audio_plan.as_ref() {
        let sliced_samples: usize = layout.slices.iter().map(AudioSlice::duration_samples).sum();
        return sliced_samples.max(processed_audio.processed_samples);
    }
    {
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
}

fn expand_and_merge_keep_spans(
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

fn build_packed_audio_materialization_plan(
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

fn pack_processed_spans_into_windows(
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
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz).max(1);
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
fn packed_window_end(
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
fn subdivide_processed_spans_silence_aware(
    spans: &[LongFormVadSlice],
    sample_rate_hz: u32,
    options: &LongFormOptions,
    samples: &[f32],
    timeline: &TimelineMap,
) -> Vec<LongFormVadSlice> {
    let chunk_samples = seconds_to_samples(options.chunk_seconds, sample_rate_hz).max(1);
    let max_chunk_samples =
        executor_window_limit_samples_checked(options.max_chunk_seconds, sample_rate_hz).max(1);
    let min_chunk_samples = seconds_to_samples(options.min_chunk_seconds, sample_rate_hz);
    let search_samples = seconds_to_samples(options.energy_split_search_seconds, sample_rate_hz);
    let silence_threshold_linear = 10.0_f32.powf(options.energy_silence_threshold_db / 20.0);
    let mut out = Vec::with_capacity(spans.len());
    for span in spans {
        let span_len = span.end_sample.saturating_sub(span.start_sample);
        if span_len <= chunk_samples.min(max_chunk_samples) {
            out.push(span.clone());
            continue;
        }
        let processed_start_seconds = samples_to_seconds(span.start_sample, sample_rate_hz);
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

// Round only after division: beyond 2^24 samples an early f32 cast can
// move an anchor away from the same boundary in the transcript assembler.
pub(super) fn samples_to_seconds(samples: usize, sample_rate_hz: u32) -> f32 {
    (samples as f64 / f64::from(sample_rate_hz)) as f32
}

fn timeline_anchor_from_samples(
    processed_sample: usize,
    original_sample: usize,
    sample_rate_hz: u32,
) -> TimelineAnchor {
    TimelineAnchor {
        processed_seconds: samples_to_seconds(processed_sample, sample_rate_hz),
        original_seconds: samples_to_seconds(original_sample, sample_rate_hz),
    }
}

fn estimate_short_slice_penalty(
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

fn estimate_boundary_penalty(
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
            let processed_seconds = samples_to_seconds(slice.content_end_sample, sample_rate_hz);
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
fn estimate_elision_penalty(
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
fn estimate_gap_edge_penalty(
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

fn estimate_seam_penalty(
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

fn vad_coalesce_gap_seconds(options: &LongFormOptions) -> f32 {
    let detector_gap_seconds = options.vad.min_silence_duration_ms as f32 / 1000.0;
    let packing_gap_seconds = (options.chunk_seconds * 0.10).clamp(0.5, 3.0);
    detector_gap_seconds
        .max(packing_gap_seconds)
        .max(options.padding_seconds * 2.0)
        .max(options.overlap_seconds * 2.0)
}

fn apply_padding(
    slices: &mut [AudioSlice],
    total_samples: usize,
    sample_rate_hz: u32,
    padding_seconds: f32,
    max_chunk_seconds: f32,
) {
    if slices.is_empty() {
        return;
    }
    let pad = seconds_to_samples(padding_seconds, sample_rate_hz);
    // The true ceiling the *padded* window (what actually gets fed to the
    // executor -- `AudioSlice::duration_samples`, not the narrower `content_*`
    // range) may never cross. Every content-producing planner already bounds
    // its `content_end_sample` by this same `max_chunk_seconds` (see
    // `extend_energy_slices_for_span` / `extend_vad_slices_for_span` /
    // `plan_fixed_slices`'s `hard_end`/`max_chunk_samples`), but padding used
    // to add a flat `padding_seconds` on top unconditionally: a chunk whose
    // content already sat at (or right up against) the cap got pushed past
    // it by padding alone, reproducing the exact "30.2s exceeds the 30s
    // per-chunk cap" shape (a 30.0s content chunk plus 0.25s padding,
    // clamped by `total_samples` down to a 0.2s overshoot when little audio
    // remained past it) even after the content-side merge bug is fixed.
    // Shrink padding, never content, to keep the fed window inside the cap.
    let max_chunk_samples =
        executor_window_limit_samples_checked(max_chunk_seconds, sample_rate_hz).max(1);
    for slice in slices.iter_mut() {
        let content_len = slice
            .content_end_sample
            .saturating_sub(slice.content_start_sample);
        let pad_budget = max_chunk_samples.saturating_sub(content_len);
        let side_pad = pad.min(pad_budget / 2);
        slice.start_sample = slice.content_start_sample.saturating_sub(side_pad);
        slice.end_sample = (slice.content_end_sample + side_pad).min(total_samples);
    }
}

fn find_lowest_energy_split(samples: &[f32], start: usize, end: usize) -> Option<usize> {
    lowest_energy_split_with_rms(samples, start, end).map(|(index, _)| index)
}

/// Lowest-energy frame midpoint in `[start, end)` together with its RMS, so
/// callers can distinguish a genuine pause (RMS at/below the silence threshold)
/// from a cut forced through voiced speech.
fn lowest_energy_split_with_rms(samples: &[f32], start: usize, end: usize) -> Option<(usize, f32)> {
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
fn first_low_energy_split(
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

pub(super) fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for sample in samples {
        let value = *sample as f64;
        sum += value * value;
    }
    (sum / samples.len() as f64).sqrt() as f32
}

pub(super) fn seconds_to_samples(seconds: f32, sample_rate_hz: u32) -> usize {
    ((seconds.max(0.0)) * sample_rate_hz as f32).round() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::longform::{
        LongFormMode, LongFormOptions, LongFormSlicePlan, executor_window_limit_samples,
    };
    use std::num::NonZeroU32;

    #[test]
    fn long_timeline_anchors_round_after_sample_conversion() {
        let anchor = timeline_anchor_from_samples(16_800_001, 17_600_001, 16_000);
        assert_eq!(anchor.processed_seconds, 1050.0_f32.next_up());
        assert_eq!(anchor.original_seconds, 1100.0_f32.next_up());
    }

    fn options_with_mode(mode: LongFormMode) -> LongFormOptions {
        LongFormOptions {
            mode,
            ..LongFormOptions::default()
        }
    }

    /// Reports both real speech regions of `auto_mode_prefers_vad_provider_for_long_audio`'s
    /// fixture (a leading and a trailing tone burst around a silent middle).
    /// It used to report only the leading burst, silently treating the
    /// trailing (equally loud) burst as non-speech -- exactly the kind of
    /// audible drop `enforce_coverage_dominance` now disqualifies a
    /// candidate for, so a VAD provider that actually covers the audio is
    /// needed to keep testing "auto mode prefers a real VAD provider" rather
    /// than "auto mode disqualifies a broken one" (that is covered by
    /// `auto_mode_keeps_best_energy_plan_when_custom_vad_is_over_fragmented`
    /// and `auto_mode_prefers_custom_vad_when_energy_keeps_noisy_bridges`).
    struct FixedVadProvider;

    impl LongFormVadProvider for FixedVadProvider {
        fn compute_speech_slices(
            &self,
            samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
        ) -> Result<Vec<LongFormVadSlice>, String> {
            let leading_end = samples.len().min(16_000);
            let mut spans = vec![LongFormVadSlice {
                start_sample: 0,
                end_sample: leading_end,
            }];
            if samples.len() > 32_000 {
                spans.push(LongFormVadSlice {
                    start_sample: samples.len() - 16_000,
                    end_sample: samples.len(),
                });
            }
            Ok(spans)
        }
    }

    /// Test shims for the two penalty estimators: the audibility reference is
    /// derived from the same samples and layout the penalty is measured on,
    /// exactly as `build_auto_plan_candidate` does it.
    fn elision_penalty_of(samples: &[f32], layout: &LongFormPlanningLayout) -> usize {
        estimate_elision_penalty(
            samples,
            layout,
            &layout_audibility_reference(samples, 16_000, layout),
        )
    }

    fn gap_edge_penalty_of(
        samples: &[f32],
        layout: &LongFormPlanningLayout,
        options: &LongFormOptions,
    ) -> usize {
        estimate_gap_edge_penalty(
            samples,
            layout,
            16_000,
            options,
            &layout_audibility_reference(samples, 16_000, layout),
        )
    }

    fn tone(samples: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(samples);
        for i in 0..samples {
            let t = i as f32 / 16_000.0;
            out.push((t * 2.0 * std::f32::consts::PI * 220.0).sin() * 0.2);
        }
        out
    }

    fn scaled_tone(samples: usize, scale: f32) -> Vec<f32> {
        tone(samples)
            .into_iter()
            .map(|sample| sample * scale)
            .collect()
    }

    #[test]
    fn fixed_mode_generates_multiple_slices() {
        let mut options = options_with_mode(LongFormMode::Fixed);
        options.chunk_seconds = 2.0;
        options.overlap_seconds = 0.5;
        let plan = plan_longform_slices(&tone(16_000 * 6), 16_000, &options, None).unwrap();
        assert!(plan.slices.len() >= 3);
        assert_eq!(plan.slices[0].content_start_sample, 0);
    }

    #[test]
    fn energy_mode_splits_long_audio() {
        let mut samples = tone(16_000 * 6);
        for sample in samples
            .iter_mut()
            .take(16_000 * 3 + 2000)
            .skip(16_000 * 3 - 2000)
        {
            *sample = 0.0;
        }
        let mut options = options_with_mode(LongFormMode::Energy);
        options.chunk_seconds = 2.0;
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert!(plan.slices.len() >= 2);
    }

    #[test]
    fn packed_energy_candidate_removes_long_silence_gaps() {
        let mut samples = tone(16_000);
        samples.extend(vec![0.0; 16_000 * 12]);
        samples.extend(tone(16_000));
        let options = LongFormOptions::default();
        let layout = plan_packed_energy_layout(&samples, 16_000, &options, &|| false)
            .expect("planning")
            .expect("packed");
        assert_eq!(layout.slices.len(), 1);
        assert!(layout.processed_audio.is_none());
        assert!(
            layout
                .packed_audio_plan
                .as_ref()
                .expect("materialization plan")
                .processed_samples
                < samples.len() / 2
        );
        let timeline = layout.timeline;
        assert!(timeline.map_processed_to_original_seconds(0.0) < 0.5);
        assert!(timeline.map_processed_to_original_seconds(1.5) > 10.0);
    }

    #[test]
    fn energy_mode_keeps_moderate_pauses_inside_one_chunk() {
        let mut samples = tone(16_000 * 10);
        samples.extend(vec![0.0; 16_000 * 3]);
        samples.extend(tone(16_000 * 10));
        let options = LongFormOptions::default();
        assert!(
            plan_packed_energy_layout(&samples, 16_000, &options, &|| false)
                .expect("planning")
                .is_some()
        );
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert_eq!(plan.slices.len(), 1);
        assert!(plan.processed_audio.is_none());
    }

    #[test]
    fn empty_audio_returns_empty_plan() {
        let plan = plan_longform_slices(&[], 16_000, &LongFormOptions::default(), None).unwrap();
        assert!(plan.slices.is_empty());
    }

    #[test]
    fn window_limit_overflow_fails_before_slicing() {
        let mut options = options_with_mode(LongFormMode::Fixed);
        options.max_chunk_seconds = 2_f32.powi(usize::BITS as i32 - 1);
        assert!(plan_longform_slices(&[0.0], 1, &options, None).is_ok());
        for (seconds, hz) in [(options.max_chunk_seconds, 2), (2_f32.powi(121), 16_000)] {
            options.max_chunk_seconds = seconds;
            assert!(matches!(
                plan_longform_slices(&[0.0], hz, &options, None),
                Err(LongFormSliceError::InvalidOptions { .. })
            ));
        }
    }

    #[test]
    fn invalid_sample_rate_fails_closed() {
        let error =
            plan_longform_slices(&tone(1600), 0, &LongFormOptions::default(), None).unwrap_err();
        assert!(matches!(error, LongFormSliceError::InvalidSampleRate));
    }

    #[test]
    fn auto_mode_prefers_vad_provider_for_long_audio() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 1.0;
        let mut samples = tone(16_000);
        samples.extend(vec![0.0; 16_000 * 2]);
        samples.extend(tone(16_000));
        let plan =
            plan_longform_slices(&samples, 16_000, &options, Some(&FixedVadProvider)).unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert!(
            provenance.contains("vad-identity") || provenance.contains("vad-packed"),
            "custom VAD must participate in Auto, got {provenance}"
        );
        assert_eq!(plan.slices.len(), 2, "{provenance}");
        // Both real speech regions must survive -- only the true silence
        // between them may be elided.
        if let Some(processed) = plan.processed_audio.as_ref() {
            assert!(
                processed.len() >= 16_000 * 2,
                "packed plan dropped a speech island: {} samples ({provenance})",
                processed.len()
            );
        } else {
            assert!(
                plan.slices
                    .iter()
                    .all(|slice| slice.kind == AudioSliceKind::Vad),
                "{provenance}"
            );
            assert_eq!(plan.slices[0].content_start_sample, 0);
            assert_eq!(
                plan.slices.last().unwrap().content_end_sample,
                samples.len()
            );
        }
    }

    #[test]
    fn vad_mode_falls_back_to_energy_when_provider_is_unavailable() {
        let mut options = options_with_mode(LongFormMode::Vad);
        options.chunk_seconds = 2.0;
        options.fallback_to_energy_when_vad_unavailable = true;
        let samples = tone(16_000 * 6);
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert!(!plan.slices.is_empty());
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy);
    }

    #[test]
    fn vad_mode_fails_closed_when_provider_is_unavailable_and_fallback_is_disabled() {
        let mut options = options_with_mode(LongFormMode::Vad);
        options.fallback_to_energy_when_vad_unavailable = false;
        let samples = tone(16_000 * 2);
        let error = plan_longform_slices(&samples, 16_000, &options, None).unwrap_err();
        assert!(matches!(error, LongFormSliceError::VadUnavailable));
    }

    #[test]
    fn mid_provider_cancel_stops_planning_before_materialization() {
        use std::cell::Cell;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct CancelFromInsideProvider {
            canceled: Arc<AtomicBool>,
            legacy_calls: Arc<AtomicUsize>,
        }

        impl LongFormVadProvider for CancelFromInsideProvider {
            fn compute_speech_slices(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
            ) -> Result<Vec<LongFormVadSlice>, String> {
                self.legacy_calls.fetch_add(1, Ordering::Relaxed);
                Ok(Vec::new())
            }

            fn compute_speech_slices_cancellable(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
                canceled: &dyn Fn() -> bool,
            ) -> Result<Vec<LongFormVadSlice>, LongFormVadProviderError> {
                self.canceled.store(true, Ordering::Release);
                assert!(
                    canceled(),
                    "provider must observe the request cancel source"
                );
                Err(LongFormVadProviderError::Canceled)
            }
        }

        let canceled = Arc::new(AtomicBool::new(false));
        let legacy_calls = Arc::new(AtomicUsize::new(0));
        let provider = CancelFromInsideProvider {
            canceled: Arc::clone(&canceled),
            legacy_calls: Arc::clone(&legacy_calls),
        };
        let gate_called = Cell::new(false);
        let options = options_with_mode(LongFormMode::Vad);

        let error = plan_longform_slices_with_materialization_gate(
            &tone(16_000 * 2),
            16_000,
            &options,
            Some(&provider),
            &|| canceled.load(Ordering::Acquire),
            |_| {
                gate_called.set(true);
                Ok::<(), ()>(())
            },
        )
        .expect_err("mid-provider cancellation must stop planning");

        assert!(matches!(
            error,
            LongFormSlicePlanningError::Planning(LongFormSliceError::Canceled)
        ));
        assert_eq!(legacy_calls.load(Ordering::Relaxed), 0);
        assert!(!gate_called.get());
    }

    #[test]
    fn vad_mode_coalesces_short_adjacent_speech_chunks() {
        struct FragmentedVadProvider;
        impl LongFormVadProvider for FragmentedVadProvider {
            fn compute_speech_slices(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
            ) -> Result<Vec<LongFormVadSlice>, String> {
                Ok(vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000,
                    },
                    LongFormVadSlice {
                        start_sample: 16_400,
                        end_sample: 32_000,
                    },
                    LongFormVadSlice {
                        start_sample: 40_000,
                        end_sample: 56_000,
                    },
                ])
            }
        }

        let mut options = options_with_mode(LongFormMode::Vad);
        options.chunk_seconds = 4.0;
        options.min_chunk_seconds = 2.5;
        options.vad.min_silence_duration_ms = 100;
        let samples = tone(16_000 * 6);
        let plan =
            plan_longform_slices(&samples, 16_000, &options, Some(&FragmentedVadProvider)).unwrap();
        assert!(
            plan.slices.len() <= 2,
            "coalesced slices: {}",
            plan.slices.len()
        );
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Vad);
    }

    #[test]
    fn vad_mode_packs_adjacent_speech_regions_across_moderate_pauses() {
        struct PausedVadProvider;
        impl LongFormVadProvider for PausedVadProvider {
            fn compute_speech_slices(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
            ) -> Result<Vec<LongFormVadSlice>, String> {
                Ok(vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 4,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 5,
                        end_sample: 16_000 * 9,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 11,
                        end_sample: 16_000 * 15,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 25,
                        end_sample: 16_000 * 29,
                    },
                ])
            }
        }

        let mut options = options_with_mode(LongFormMode::Vad);
        options.chunk_seconds = 30.0;
        options.padding_seconds = 0.25;
        options.overlap_seconds = 0.5;
        options.vad.min_silence_duration_ms = 450;
        let samples = tone(16_000 * 30);
        let plan =
            plan_longform_slices(&samples, 16_000, &options, Some(&PausedVadProvider)).unwrap();
        assert_eq!(plan.slices.len(), 2);
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Vad);
        assert!(plan.slices[0].content_end_sample >= 16_000 * 15);
        assert!(plan.slices[1].content_start_sample >= 16_000 * 25);
    }

    #[test]
    fn auto_mode_keeps_best_energy_plan_when_custom_vad_is_over_fragmented() {
        // The over-fragmented VAD claims speech is only the nine 1s tone
        // bursts and that the 2s, 0.1-scaled tone between each burst is
        // non-speech. That bridge tone (~-34 dBFS) is well above the
        // absolute silence floor (-38 dBFS default), so it reads as
        // "possibly speech" by the conservative standard
        // `enforce_coverage_dominance` applies: both the packed and identity
        // Vad candidates built from this provider get disqualified outright
        // rather than merely outscored, and a full-coverage plan wins
        // instead (which kind -- Energy or Fixed -- wins between themselves
        // is incidental to what this test checks).
        struct OverFragmentedVadProvider;
        impl LongFormVadProvider for OverFragmentedVadProvider {
            fn compute_speech_slices(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
            ) -> Result<Vec<LongFormVadSlice>, String> {
                let mut slices = Vec::new();
                for index in 0..9 {
                    let start = index * 16_000 * 3;
                    slices.push(LongFormVadSlice {
                        start_sample: start,
                        end_sample: start + 16_000,
                    });
                }
                Ok(slices)
            }
        }

        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 8.0;
        options.min_chunk_seconds = 1.0;
        let mut samples = Vec::new();
        for index in 0..9 {
            samples.extend(tone(16_000));
            if index < 8 {
                samples.extend(scaled_tone(16_000 * 2, 0.1));
            }
        }
        let plan =
            plan_longform_slices(&samples, 16_000, &options, Some(&OverFragmentedVadProvider))
                .unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert!(!plan.slices.is_empty());
        assert!(
            matches!(
                plan.slices[0].kind,
                AudioSliceKind::Energy | AudioSliceKind::Fixed
            ),
            "{provenance}"
        );
        assert!(
            plan.processed_audio.is_none(),
            "the winning plan must keep the full recording, not a packed/elided one: {provenance}"
        );
        assert!(
            provenance.contains("core.longform.auto.disqualified:vad-packed:coverage_dominance"),
            "{provenance}"
        );
        assert!(
            provenance.contains("core.longform.auto.disqualified:vad-identity:coverage_dominance"),
            "{provenance}"
        );
    }

    #[test]
    fn auto_mode_can_choose_packed_vad_candidate_for_large_gaps() {
        struct SparseVadProvider;
        impl LongFormVadProvider for SparseVadProvider {
            fn compute_speech_slices(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
            ) -> Result<Vec<LongFormVadSlice>, String> {
                Ok(vec![
                    LongFormVadSlice {
                        start_sample: 16_000 * 2,
                        end_sample: 16_000 * 3,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 20,
                        end_sample: 16_000 * 21,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 35,
                        end_sample: 16_000 * 36,
                    },
                ])
            }
        }

        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let samples = vec![0.0; 16_000 * 40];
        let plan =
            plan_longform_slices(&samples, 16_000, &options, Some(&SparseVadProvider)).unwrap();
        assert!(plan.processed_audio.is_some());
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Vad);
        assert!(plan.slices.len() <= 2);
        assert!(plan.processed_audio.as_ref().expect("processed").len() < samples.len() / 3);
    }

    #[test]
    fn auto_mode_disqualifies_custom_vad_that_drops_an_audible_bridge() {
        // Previously named `auto_mode_prefers_custom_vad_when_energy_keeps_noisy_bridges`:
        // this provider reports the 10s, 0.4-scaled tone "bridges" between
        // bursts as non-speech, and the old auto-planner preferred it over
        // Energy (which keeps the bridges) purely because it processed fewer
        // samples. That bridge tone is ~-25 dBFS -- clearly audible, well
        // above the -38 dBFS absolute silence floor -- so an external VAD's
        // opinion that it is "non-speech noise" is no longer trusted enough
        // to drop it silently: `enforce_coverage_dominance` disqualifies both
        // Vad candidates outright, and Energy's full-coverage plan (which
        // keeps the bridges) wins instead.
        struct SpeechOnlyVadProvider;
        impl LongFormVadProvider for SpeechOnlyVadProvider {
            fn compute_speech_slices(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
            ) -> Result<Vec<LongFormVadSlice>, String> {
                Ok(vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 12,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 22,
                        end_sample: 16_000 * 34,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 44,
                        end_sample: 16_000 * 56,
                    },
                ])
            }
        }

        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.min_chunk_seconds = 1.0;
        options.padding_seconds = 0.0;
        options.vad.threshold = 0.1;

        let mut samples = tone(16_000 * 12);
        samples.extend(scaled_tone(16_000 * 10, 0.4));
        samples.extend(tone(16_000 * 12));
        samples.extend(scaled_tone(16_000 * 10, 0.4));
        samples.extend(tone(16_000 * 12));

        let plan =
            plan_longform_slices(&samples, 16_000, &options, Some(&SpeechOnlyVadProvider)).unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
        assert!(
            plan.processed_audio.is_none(),
            "the winning plan must keep the audible bridges, not drop them: {provenance}"
        );
        assert!(
            provenance.contains("core.longform.auto.disqualified:vad-packed:coverage_dominance"),
            "{provenance}"
        );
        assert!(
            provenance.contains("core.longform.auto.disqualified:vad-identity:coverage_dominance"),
            "{provenance}"
        );
    }

    #[test]
    fn auto_mode_considers_custom_vad_without_energy_prefilter() {
        struct SparseVadProvider;
        impl LongFormVadProvider for SparseVadProvider {
            fn compute_speech_slices(
                &self,
                _samples: &[f32],
                _sample_rate_hz: u32,
                _options: &LongFormOptions,
            ) -> Result<Vec<LongFormVadSlice>, String> {
                Ok(vec![
                    LongFormVadSlice {
                        start_sample: 16_000 * 2,
                        end_sample: 16_000 * 3,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 20,
                        end_sample: 16_000 * 21,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 35,
                        end_sample: 16_000 * 36,
                    },
                ])
            }
        }

        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let samples = tone(16_000 * 40);
        let plan =
            plan_longform_slices(&samples, 16_000, &options, Some(&SparseVadProvider)).unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert!(provenance.contains("vad-"), "{provenance}");
    }

    #[test]
    fn auto_mode_prunes_vad_candidate_when_energy_packed_dominates_it() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 8.0;
        options.padding_seconds = 0.0;
        let packed_slices = vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 4,
            content_start_sample: 0,
            content_end_sample: 16_000 * 4,
        }];
        let samples = tone(16_000 * 4);
        let energy_candidate = build_auto_plan_candidate(
            AudioSliceKind::Energy,
            LongFormPlanningLayout {
                slices: packed_slices.clone(),
                processed_audio: Some(samples.clone()),
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &samples,
            16_000 * 20,
            16_000,
            &options,
        );
        let vad_candidate = build_auto_plan_candidate(
            AudioSliceKind::Vad,
            LongFormPlanningLayout {
                slices: packed_slices,
                processed_audio: Some(samples.clone()),
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &samples,
            16_000 * 20,
            16_000,
            &options,
        );
        let mut candidates = vec![vad_candidate, energy_candidate];
        prune_dominated_vad_candidates(&mut candidates);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].kind, AudioSliceKind::Energy);
    }

    #[test]
    fn auto_mode_penalizes_marginal_packed_candidate_when_identity_has_same_chunk_count() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let samples = tone(16_000 * 10);
        let slices = vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 10,
            content_start_sample: 0,
            content_end_sample: 16_000 * 10,
        }];
        let identity_candidate = build_auto_plan_candidate(
            AudioSliceKind::Energy,
            LongFormPlanningLayout {
                slices: slices.clone(),
                processed_audio: None,
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &samples,
            16_000 * 120,
            16_000,
            &options,
        );
        let marginal_packed_candidate = build_auto_plan_candidate(
            AudioSliceKind::Energy,
            LongFormPlanningLayout {
                slices,
                processed_audio: Some(tone(identity_candidate.processed_samples - 16_000 * 3)),
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &samples,
            16_000 * 120,
            16_000,
            &options,
        );
        let mut candidates = vec![marginal_packed_candidate, identity_candidate];
        let provenance =
            apply_marginal_packed_penalties(&mut candidates, 16_000 * 120, 16_000, &options);
        candidates.sort_by(compare_auto_plan_candidates);
        assert_eq!(candidates.len(), 2);
        assert!(!layout_uses_packed_timeline(&candidates[0].layout));
        assert!(provenance.iter().any(|entry| {
            entry.contains("core.longform.auto.penalized:energy-packed")
                && entry.contains("identity_chunks=1:packed_chunks=1")
        }));
        assert!(candidates[1].contextual_penalty > 0);
    }

    #[test]
    fn auto_mode_penalizes_packed_candidate_when_it_adds_chunks_without_chunk_scale_savings() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;

        let identity_candidate = AutoPlanCandidate {
            kind: AudioSliceKind::Energy,
            score: 1_000,
            processed_samples: 16_000 * 139,
            short_slice_penalty: 0,
            boundary_penalty: 400,
            elision_penalty: 0,
            gap_edge_penalty: 0,
            seam_penalty: 0,
            extra_chunk_penalty: 160_000,
            stability_bias: 0,
            contextual_credit: 0,
            contextual_penalty: 0,
            layout: LongFormPlanningLayout {
                slices: (0..5)
                    .map(|index| AudioSlice {
                        index,
                        kind: AudioSliceKind::Energy,
                        start_sample: index * 16_000 * 30,
                        end_sample: (index + 1) * 16_000 * 30,
                        content_start_sample: index * 16_000 * 30,
                        content_end_sample: (index + 1) * 16_000 * 30,
                    })
                    .collect(),
                processed_audio: None,
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
        };
        let packed_candidate = AutoPlanCandidate {
            kind: AudioSliceKind::Energy,
            score: 900,
            processed_samples: 16_000 * 118,
            short_slice_penalty: 170_000,
            boundary_penalty: 2_200,
            elision_penalty: 52_000,
            gap_edge_penalty: 0,
            seam_penalty: 10_000,
            extra_chunk_penalty: 200_000,
            stability_bias: 0,
            contextual_credit: 0,
            contextual_penalty: 0,
            layout: LongFormPlanningLayout {
                slices: (0..6)
                    .map(|index| AudioSlice {
                        index,
                        kind: AudioSliceKind::Energy,
                        start_sample: index * 16_000 * 24,
                        end_sample: (index + 1) * 16_000 * 24,
                        content_start_sample: index * 16_000 * 24,
                        content_end_sample: (index + 1) * 16_000 * 24,
                    })
                    .collect(),
                processed_audio: None,
                packed_audio_plan: Some(PackedAudioMaterializationPlan {
                    spans: vec![
                        LongFormVadSlice {
                            start_sample: 0,
                            end_sample: 16_000 * 20,
                        };
                        6
                    ],
                    seam_samples: 16_000 / 10,
                    processed_samples: 16_000 * 118,
                }),
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
        };

        let mut candidates = vec![packed_candidate, identity_candidate];
        let provenance =
            apply_marginal_packed_penalties(&mut candidates, 16_000 * 139, 16_000, &options);
        candidates.sort_by(compare_auto_plan_candidates);

        assert_eq!(candidates[0].kind, AudioSliceKind::Energy);
        assert!(
            !layout_uses_packed_timeline(&candidates[0].layout),
            "{candidates:#?}"
        );
        assert!(
            provenance
                .iter()
                .any(|entry| entry.contains("identity_chunks=5:packed_chunks=6")),
            "{provenance:?}"
        );
    }

    #[test]
    fn auto_mode_penalizes_marginal_vad_candidate_when_energy_shape_matches() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let mut samples = tone(16_000 * 4);
        samples.extend(vec![0.0; 16_000]);
        samples.extend(tone(16_000 * 4));
        let energy_candidate = build_auto_plan_candidate(
            AudioSliceKind::Energy,
            LongFormPlanningLayout {
                slices: vec![
                    AudioSlice {
                        index: 0,
                        kind: AudioSliceKind::Energy,
                        start_sample: 0,
                        end_sample: 16_000 * 3 + 16_000 / 2,
                        content_start_sample: 0,
                        content_end_sample: 16_000 * 3 + 16_000 / 2,
                    },
                    AudioSlice {
                        index: 1,
                        kind: AudioSliceKind::Energy,
                        start_sample: 16_000 * 3 + 16_000 / 2,
                        end_sample: 16_000 * 9,
                        content_start_sample: 16_000 * 3 + 16_000 / 2,
                        content_end_sample: 16_000 * 9,
                    },
                ],
                processed_audio: Some(samples.clone()),
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &samples,
            16_000 * 9,
            16_000,
            &options,
        );
        let vad_candidate = build_auto_plan_candidate(
            AudioSliceKind::Vad,
            LongFormPlanningLayout {
                slices: vec![
                    AudioSlice {
                        index: 0,
                        kind: AudioSliceKind::Vad,
                        start_sample: 0,
                        end_sample: 16_000 * 4 + 16_000 / 2,
                        content_start_sample: 0,
                        content_end_sample: 16_000 * 4 + 16_000 / 2,
                    },
                    AudioSlice {
                        index: 1,
                        kind: AudioSliceKind::Vad,
                        start_sample: 16_000 * 5,
                        end_sample: 16_000 * 9,
                        content_start_sample: 16_000 * 5,
                        content_end_sample: 16_000 * 9,
                    },
                ],
                processed_audio: Some(samples[..(16_000 * 8 + 16_000 / 2)].to_vec()),
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &samples,
            16_000 * 9,
            16_000,
            &options,
        );
        assert!(vad_candidate.boundary_penalty < energy_candidate.boundary_penalty);
        let mut candidates = vec![vad_candidate, energy_candidate];
        let provenance =
            apply_marginal_vad_penalties(&mut candidates, 16_000 * 9, 16_000, &options);
        candidates.sort_by(compare_auto_plan_candidates);
        assert!(provenance.is_empty());
        assert_eq!(candidates[0].kind, AudioSliceKind::Vad);
        assert_eq!(candidates[0].contextual_penalty, 0);
    }

    #[test]
    fn auto_mode_rewards_material_vad_boundary_gain_for_matching_shape() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;

        let energy_candidate = AutoPlanCandidate {
            kind: AudioSliceKind::Energy,
            score: 1000,
            processed_samples: 16_000 * 30,
            short_slice_penalty: 0,
            boundary_penalty: 700,
            elision_penalty: 0,
            gap_edge_penalty: 0,
            seam_penalty: 0,
            extra_chunk_penalty: 40_000,
            stability_bias: 0,
            contextual_credit: 0,
            contextual_penalty: 0,
            layout: LongFormPlanningLayout {
                slices: vec![
                    AudioSlice {
                        index: 0,
                        kind: AudioSliceKind::Energy,
                        start_sample: 0,
                        end_sample: 16_000 * 15,
                        content_start_sample: 0,
                        content_end_sample: 16_000 * 15,
                    },
                    AudioSlice {
                        index: 1,
                        kind: AudioSliceKind::Energy,
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 30,
                        content_start_sample: 16_000 * 15,
                        content_end_sample: 16_000 * 30,
                    },
                ],
                processed_audio: None,
                packed_audio_plan: Some(PackedAudioMaterializationPlan {
                    spans: vec![
                        LongFormVadSlice {
                            start_sample: 0,
                            end_sample: 16_000 * 15,
                        },
                        LongFormVadSlice {
                            start_sample: 16_000 * 15,
                            end_sample: 16_000 * 30,
                        },
                    ],
                    seam_samples: 0,
                    processed_samples: 16_000 * 30,
                }),
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
        };
        let vad_candidate = AutoPlanCandidate {
            kind: AudioSliceKind::Vad,
            score: 1200,
            processed_samples: 16_000 * 30,
            short_slice_penalty: 0,
            boundary_penalty: 100,
            elision_penalty: 0,
            gap_edge_penalty: 0,
            seam_penalty: 0,
            extra_chunk_penalty: 40_000,
            stability_bias: 0,
            contextual_credit: 0,
            contextual_penalty: 0,
            layout: LongFormPlanningLayout {
                slices: vec![
                    AudioSlice {
                        index: 0,
                        kind: AudioSliceKind::Vad,
                        start_sample: 0,
                        end_sample: 16_000 * 15,
                        content_start_sample: 0,
                        content_end_sample: 16_000 * 15,
                    },
                    AudioSlice {
                        index: 1,
                        kind: AudioSliceKind::Vad,
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 30,
                        content_start_sample: 16_000 * 15,
                        content_end_sample: 16_000 * 30,
                    },
                ],
                processed_audio: None,
                packed_audio_plan: Some(PackedAudioMaterializationPlan {
                    spans: vec![
                        LongFormVadSlice {
                            start_sample: 0,
                            end_sample: 16_000 * 15,
                        },
                        LongFormVadSlice {
                            start_sample: 16_000 * 15,
                            end_sample: 16_000 * 30,
                        },
                    ],
                    seam_samples: 0,
                    processed_samples: 16_000 * 30,
                }),
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
        };

        assert!(vad_candidate.boundary_penalty < energy_candidate.boundary_penalty);
        assert!(vad_candidate.score > energy_candidate.score);

        let mut candidates = vec![vad_candidate, energy_candidate];
        let provenance = apply_material_vad_boundary_credits(&mut candidates, 16_000, &options);
        candidates.sort_by(compare_auto_plan_candidates);

        assert!(
            provenance
                .iter()
                .any(|entry| entry.contains("auto.rewarded:vad-")),
            "{provenance:?}"
        );
        assert_eq!(candidates[0].kind, AudioSliceKind::Vad, "{candidates:#?}");
        assert!(candidates[0].contextual_credit > 0);
    }

    #[test]
    fn auto_mode_does_not_reward_vad_boundary_gain_when_fragmentation_overhead_cancels_it() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;

        let energy_candidate = AutoPlanCandidate {
            kind: AudioSliceKind::Energy,
            score: 1000,
            processed_samples: 16_000 * 30,
            short_slice_penalty: 0,
            boundary_penalty: 600,
            elision_penalty: 0,
            gap_edge_penalty: 0,
            seam_penalty: 0,
            extra_chunk_penalty: 40_000,
            stability_bias: 0,
            contextual_credit: 0,
            contextual_penalty: 0,
            layout: LongFormPlanningLayout {
                slices: vec![
                    AudioSlice {
                        index: 0,
                        kind: AudioSliceKind::Energy,
                        start_sample: 0,
                        end_sample: 16_000 * 15,
                        content_start_sample: 0,
                        content_end_sample: 16_000 * 15,
                    },
                    AudioSlice {
                        index: 1,
                        kind: AudioSliceKind::Energy,
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 30,
                        content_start_sample: 16_000 * 15,
                        content_end_sample: 16_000 * 30,
                    },
                ],
                processed_audio: None,
                packed_audio_plan: Some(PackedAudioMaterializationPlan {
                    spans: vec![
                        LongFormVadSlice {
                            start_sample: 0,
                            end_sample: 16_000 * 15,
                        },
                        LongFormVadSlice {
                            start_sample: 16_000 * 15,
                            end_sample: 16_000 * 30,
                        },
                    ],
                    seam_samples: 0,
                    processed_samples: 16_000 * 30,
                }),
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
        };
        let vad_candidate = AutoPlanCandidate {
            kind: AudioSliceKind::Vad,
            score: 1100,
            processed_samples: 16_000 * 30,
            short_slice_penalty: 350,
            boundary_penalty: 300,
            elision_penalty: 0,
            gap_edge_penalty: 0,
            seam_penalty: 120,
            extra_chunk_penalty: 40_000,
            stability_bias: 0,
            contextual_credit: 0,
            contextual_penalty: 0,
            layout: LongFormPlanningLayout {
                slices: vec![
                    AudioSlice {
                        index: 0,
                        kind: AudioSliceKind::Vad,
                        start_sample: 0,
                        end_sample: 16_000 * 15,
                        content_start_sample: 0,
                        content_end_sample: 16_000 * 15,
                    },
                    AudioSlice {
                        index: 1,
                        kind: AudioSliceKind::Vad,
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 30,
                        content_start_sample: 16_000 * 15,
                        content_end_sample: 16_000 * 30,
                    },
                ],
                processed_audio: None,
                packed_audio_plan: Some(PackedAudioMaterializationPlan {
                    spans: vec![
                        LongFormVadSlice {
                            start_sample: 0,
                            end_sample: 16_000 * 8,
                        },
                        LongFormVadSlice {
                            start_sample: 16_000 * 8,
                            end_sample: 16_000 * 15,
                        },
                        LongFormVadSlice {
                            start_sample: 16_000 * 15,
                            end_sample: 16_000 * 22,
                        },
                        LongFormVadSlice {
                            start_sample: 16_000 * 22,
                            end_sample: 16_000 * 30,
                        },
                    ],
                    seam_samples: 16_000 / 10,
                    processed_samples: 16_000 * 30,
                }),
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
        };

        let mut candidates = vec![vad_candidate, energy_candidate];
        let provenance = apply_material_vad_boundary_credits(&mut candidates, 16_000, &options);
        candidates.sort_by(compare_auto_plan_candidates);

        assert!(provenance.is_empty(), "{provenance:?}");
        assert_eq!(
            candidates[0].kind,
            AudioSliceKind::Energy,
            "{candidates:#?}"
        );
        assert_eq!(candidates[1].contextual_credit, 0);
    }

    #[test]
    fn boundary_penalty_prefers_quieter_internal_cuts() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let mut samples = tone(16_000 * 4);
        samples.extend(vec![0.0; 16_000]);
        samples.extend(tone(16_000 * 4));
        let loud_cut = LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Energy,
                    start_sample: 0,
                    end_sample: 16_000 * 3 + 16_000 / 2,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 3 + 16_000 / 2,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Energy,
                    start_sample: 16_000 * 3 + 16_000 / 2,
                    end_sample: 16_000 * 9,
                    content_start_sample: 16_000 * 3 + 16_000 / 2,
                    content_end_sample: 16_000 * 9,
                },
            ],
            processed_audio: None,
            packed_audio_plan: None,
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };
        let quiet_cut = LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Vad,
                    start_sample: 0,
                    end_sample: 16_000 * 4 + 16_000 / 2,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 4 + 16_000 / 2,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Vad,
                    start_sample: 16_000 * 5,
                    end_sample: 16_000 * 9,
                    content_start_sample: 16_000 * 5,
                    content_end_sample: 16_000 * 9,
                },
            ],
            processed_audio: None,
            packed_audio_plan: None,
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };
        let loud_penalty = estimate_boundary_penalty(&samples, &loud_cut, 16_000, &options);
        let quiet_penalty = estimate_boundary_penalty(&samples, &quiet_cut, 16_000, &options);
        assert!(
            quiet_penalty < loud_penalty,
            "{quiet_penalty} !< {loud_penalty}"
        );
    }

    #[test]
    fn elision_penalty_only_charges_non_silent_removed_gaps() {
        let mut silent_gap_samples = tone(16_000 * 4);
        silent_gap_samples.extend(vec![0.0; 16_000 * 2]);
        silent_gap_samples.extend(tone(16_000 * 4));

        let mut loud_gap_samples = tone(16_000 * 4);
        loud_gap_samples.extend(tone(16_000 * 2));
        loud_gap_samples.extend(tone(16_000 * 4));

        let packed_layout = LongFormPlanningLayout {
            slices: vec![AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 8,
                content_start_sample: 0,
                content_end_sample: 16_000 * 8,
            }],
            processed_audio: None,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 4,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 6,
                        end_sample: 16_000 * 10,
                    },
                ],
                seam_samples: 0,
                processed_samples: 16_000 * 8,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };

        let silent_penalty = elision_penalty_of(&silent_gap_samples, &packed_layout);
        let loud_penalty = elision_penalty_of(&loud_gap_samples, &packed_layout);
        assert_eq!(silent_penalty, 0);
        assert!(loud_penalty > 0, "{loud_penalty}");
    }

    /// Regression test for the long-form code-switch bug: a packed plan whose
    /// single kept span truncates the recording (the elided part is *after*
    /// the last span, not between two spans) must be penalized just as much
    /// as an equivalent interior gap when the truncated part is non-silent.
    #[test]
    fn elision_penalty_charges_head_and_tail_truncation_like_an_interior_gap() {
        // Kept span covers only the middle third; loud audio is truncated
        // both before the first span and after the last one.
        let mut truncated_both_ends_samples = tone(16_000 * 2);
        truncated_both_ends_samples.extend(tone(16_000 * 4));
        truncated_both_ends_samples.extend(tone(16_000 * 2));
        let truncated_both_ends_layout = LongFormPlanningLayout {
            slices: vec![AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 4,
                content_start_sample: 0,
                content_end_sample: 16_000 * 4,
            }],
            processed_audio: None,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![LongFormVadSlice {
                    start_sample: 16_000 * 2,
                    end_sample: 16_000 * 6,
                }],
                seam_samples: 0,
                processed_samples: 16_000 * 4,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };

        // Same shape, but the truncated head/tail are true silence -- must
        // stay free, exactly like an interior gap of true silence.
        let mut truncated_silent_ends_samples = vec![0.0_f32; 16_000 * 2];
        truncated_silent_ends_samples.extend(tone(16_000 * 4));
        truncated_silent_ends_samples.extend(vec![0.0_f32; 16_000 * 2]);

        let single_span_penalty =
            elision_penalty_of(&truncated_both_ends_samples, &truncated_both_ends_layout);
        let silent_ends_penalty =
            elision_penalty_of(&truncated_silent_ends_samples, &truncated_both_ends_layout);
        assert!(
            single_span_penalty > 0,
            "loud head/tail truncation must be penalized: {single_span_penalty}"
        );
        assert_eq!(
            silent_ends_penalty, 0,
            "truly silent head/tail truncation must stay free"
        );

        // An equivalent two-span layout that drops the same amount of loud
        // audio, but as one interior gap instead of head+tail, must charge
        // (approximately) the same total penalty -- head/tail truncation is
        // not a discount.
        let interior_gap_layout = LongFormPlanningLayout {
            slices: vec![AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 4,
                content_start_sample: 0,
                content_end_sample: 16_000 * 4,
            }],
            processed_audio: None,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 2,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 6,
                        end_sample: 16_000 * 8,
                    },
                ],
                seam_samples: 0,
                processed_samples: 16_000 * 4,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };
        let interior_gap_penalty =
            elision_penalty_of(&truncated_both_ends_samples, &interior_gap_layout);
        assert_eq!(
            single_span_penalty, interior_gap_penalty,
            "head+tail truncation of the same loud audio must cost the same as an interior gap"
        );
    }

    #[test]
    fn gap_edge_penalty_only_charges_non_quiet_gap_edges() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.padding_seconds = 0.0;

        let mut quiet_edge_gap_samples = tone(16_000 * 4);
        quiet_edge_gap_samples.extend(vec![0.0; 16_000 / 2]);
        quiet_edge_gap_samples.extend(scaled_tone(16_000, 0.35));
        quiet_edge_gap_samples.extend(vec![0.0; 16_000 / 2]);
        quiet_edge_gap_samples.extend(tone(16_000 * 4));

        let mut loud_edge_gap_samples = tone(16_000 * 4);
        loud_edge_gap_samples.extend(scaled_tone(16_000 / 2, 0.35));
        loud_edge_gap_samples.extend(vec![0.0; 16_000]);
        loud_edge_gap_samples.extend(scaled_tone(16_000 / 2, 0.35));
        loud_edge_gap_samples.extend(tone(16_000 * 4));

        let packed_layout = LongFormPlanningLayout {
            slices: vec![AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 8,
                content_start_sample: 0,
                content_end_sample: 16_000 * 8,
            }],
            processed_audio: None,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 4,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 6,
                        end_sample: 16_000 * 10,
                    },
                ],
                seam_samples: 0,
                processed_samples: 16_000 * 8,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };

        let quiet_penalty = gap_edge_penalty_of(&quiet_edge_gap_samples, &packed_layout, &options);
        let loud_penalty = gap_edge_penalty_of(&loud_edge_gap_samples, &packed_layout, &options);
        assert_eq!(quiet_penalty, 0);
        assert!(loud_penalty > 0, "{loud_penalty}");
    }

    #[test]
    fn seam_penalty_prefers_fewer_splices_for_same_chunk_layout() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.padding_seconds = 0.25;

        let fewer_seams = LongFormPlanningLayout {
            slices: vec![AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 8,
                content_start_sample: 0,
                content_end_sample: 16_000 * 8,
            }],
            processed_audio: None,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 4,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 6,
                        end_sample: 16_000 * 10,
                    },
                ],
                seam_samples: seconds_to_samples(0.10, 16_000),
                processed_samples: 16_000 * 8 + seconds_to_samples(0.10, 16_000),
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };
        let more_seams = LongFormPlanningLayout {
            slices: vec![AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 8,
                content_start_sample: 0,
                content_end_sample: 16_000 * 8,
            }],
            processed_audio: None,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 2,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 3,
                        end_sample: 16_000 * 5,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 6,
                        end_sample: 16_000 * 8,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 9,
                        end_sample: 16_000 * 11,
                    },
                ],
                seam_samples: seconds_to_samples(0.10, 16_000),
                processed_samples: 16_000 * 8 + seconds_to_samples(0.10, 16_000) * 3,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };
        let fewer_penalty = estimate_seam_penalty(&fewer_seams, 16_000, &options);
        let more_penalty = estimate_seam_penalty(&more_seams, 16_000, &options);
        assert!(
            more_penalty > fewer_penalty,
            "{more_penalty} !> {fewer_penalty}"
        );
    }

    #[test]
    fn auto_mode_skips_duplicate_energy_like_vad_candidates() {
        let provider = EnergyLongFormVadProvider;
        let mut samples = tone(16_000 * 4);
        samples.extend(vec![0.0; 16_000 * 12]);
        samples.extend(tone(16_000 * 4));
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 8.0;
        let plan = plan_longform_slices(&samples, 16_000, &options, Some(&provider)).unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert!(provenance.contains("energy-packed"), "{provenance}");
        assert!(!provenance.contains("vad-"), "{provenance}");
    }

    #[test]
    fn auto_mode_prefers_packed_timeline_for_large_silence_gaps() {
        let mut samples = Vec::new();
        for _ in 0..5 {
            samples.extend(tone(16_000 * 4));
            samples.extend(vec![0.0; 16_000 * 12]);
        }
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert!(plan.processed_audio.is_some());
        assert!(plan.slices.len() <= 3);
        assert!(plan.processed_audio.as_ref().expect("processed").len() < samples.len() / 2);
    }

    #[test]
    fn packed_materialization_gate_runs_before_the_pcm_allocation() {
        let mut samples = Vec::new();
        for _ in 0..5 {
            samples.extend(tone(16_000 * 4));
            samples.extend(vec![0.0; 16_000 * 12]);
        }
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let mut proposed_samples = None;

        let error = plan_longform_slices_with_materialization_gate(
            &samples,
            16_000,
            &options,
            None,
            &|| false,
            |count| {
                proposed_samples = Some(count);
                Err("memory rejected")
            },
        )
        .expect_err("the gate must stop packed materialization");

        assert!(matches!(
            error,
            LongFormSlicePlanningError::PackedAudioAdmission("memory rejected")
        ));
        let proposed_samples = proposed_samples.expect("packed candidate reached admission");
        assert!(proposed_samples > 0);
        assert!(proposed_samples < samples.len() / 2);
    }

    #[test]
    fn auto_mode_can_elide_cumulative_moderate_gaps() {
        let mut samples = Vec::new();
        for index in 0..4 {
            samples.extend(tone(16_000 * 4));
            if index < 3 {
                samples.extend(vec![0.0; 16_000 * 6]);
            }
        }
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert!(
            plan.processed_audio.is_some(),
            "expected packed timeline candidate"
        );
        assert!(plan.processed_audio.as_ref().expect("processed").len() < samples.len());
        assert!(
            plan.slices.len() <= 2,
            "packed slices: {}",
            plan.slices.len()
        );
    }

    #[test]
    fn auto_mode_prefers_identity_when_same_chunk_packed_savings_are_marginal() {
        let mut samples = Vec::new();
        for index in 0..5 {
            samples.extend(tone(16_000 * 6));
            if index < 4 {
                samples.extend(vec![0.0; 16_000 * 3]);
            }
        }
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert!(plan.processed_audio.is_none(), "{provenance}");
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
        assert!(
            provenance.contains("core.longform.auto.penalized:energy-packed"),
            "{provenance}"
        );
        assert!(
            provenance.contains("core.longform.auto.selected:energy-identity"),
            "{provenance}"
        );
    }

    #[test]
    fn auto_mode_prefers_packed_for_material_quiet_gap_savings() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.padding_seconds = 0.0;

        let mut samples = tone(16_000 * 18);
        samples.extend(vec![0.0; 16_000 * 6]);
        samples.extend(tone(16_000 * 18));

        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert!(plan.processed_audio.is_some(), "{provenance}");
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
        assert!(
            provenance.contains("core.longform.auto.selected:energy-packed"),
            "{provenance}"
        );
        assert!(
            !provenance.contains("core.longform.auto.penalized:energy-packed"),
            "{provenance}"
        );
    }

    #[test]
    fn auto_mode_packs_true_silence_while_keeping_loud_gap_edges() {
        // Previously named `auto_mode_prefers_identity_when_packed_gap_edges_are_loud`:
        // under the pre-fix relative-only gate, the 0.6-scaled tone
        // immediately bordering the true 4s silent middle sat below the
        // gate degenerate-cased to the dominant tone's own level (noise_floor
        // and speech_peak both landed on the majority-amplitude frames in
        // this low-variance clip), so the VAD-detected span boundary landed
        // inside the loud edge tone instead of at the true silence
        // transition. That inflated the elided gap to include real audio,
        // which `estimate_gap_edge_penalty` correctly caught (a nonzero
        // penalty), so identity won. The absolute floor added to `vad.rs`
        // fixes the root cause: the gate can no longer rise above the
        // absolute silence threshold, so detection now finds the boundary
        // exactly at the loud-to-silent transition. The packed plan elides
        // only the true silence, keeps both loud edges, pays zero gap-edge /
        // elision penalty, and wins on its lower processed-sample count --
        // which is now a legitimate win, not a coverage bug.
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.padding_seconds = 0.0;

        let mut samples = tone(16_000 * 18);
        samples.extend(scaled_tone(16_000, 0.6));
        samples.extend(vec![0.0; 16_000 * 4]);
        samples.extend(scaled_tone(16_000, 0.6));
        samples.extend(tone(16_000 * 18));

        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        let provenance = plan.stats.provenance.join("\n");
        assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
        assert!(
            provenance.contains("core.longform.auto.selected:energy-packed"),
            "{provenance}"
        );
        assert!(
            provenance.contains(":gap_edge_penalty=0:")
                && provenance.contains(":elision_penalty=0:"),
            "the loud edges must not be charged as dropped: {provenance}"
        );
        let processed_len = plan
            .processed_audio
            .as_ref()
            .expect("packed plan elides the true silent middle")
            .len();
        // Only the ~4s true-silence middle may be elided (allow generous
        // slack for forced-cut/search-window boundary snapping); the two
        // loud 1s edge tones must survive.
        assert!(
            processed_len > samples.len() - 16_000 * 5,
            "processed_len={processed_len} dropped more than the true silent middle: {provenance}"
        );
    }

    #[test]
    fn packed_windows_apply_configured_overlap_between_chunks() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.min_chunk_seconds = 15.0;
        options.overlap_seconds = 0.5;

        let spans = vec![
            LongFormVadSlice {
                start_sample: 0,
                end_sample: 16_000 * 18,
            },
            LongFormVadSlice {
                start_sample: 16_000 * 18,
                end_sample: 16_000 * 36,
            },
            LongFormVadSlice {
                start_sample: 16_000 * 36,
                end_sample: 16_000 * 54,
            },
        ];
        let windows = pack_processed_spans_into_windows(
            &spans,
            16_000,
            &options,
            &[],
            &TimelineMap::identity(),
        );
        assert_eq!(windows.len(), 3, "{windows:#?}");
        assert!(
            windows[1].start_sample < windows[0].end_sample,
            "{windows:#?}"
        );
        assert!(
            windows[2].start_sample < windows[1].end_sample,
            "{windows:#?}"
        );
        assert_eq!(
            windows[1].start_sample,
            windows[0].end_sample.saturating_sub(16_000 / 2),
            "{windows:#?}"
        );
    }

    fn assert_plan_respects_executor_ceiling(plan: &LongFormSlicePlan, options: &LongFormOptions) {
        let limit = executor_window_limit_samples(
            options.max_chunk_seconds,
            NonZeroU32::new(plan.sample_rate_hz).expect("plan sample rate"),
        )
        .unwrap_or_else(|error| panic!("executor ceiling: {error}"));
        for slice in &plan.slices {
            assert!(
                slice.duration_samples() <= limit,
                "slice {slice:?} duration {} exceeds executor ceiling {limit}",
                slice.duration_samples()
            );
        }
    }

    fn assert_packed_windows_cover_spans(
        windows: &[LongFormVadSlice],
        spans: &[LongFormVadSlice],
        max_samples: usize,
    ) {
        assert!(!windows.is_empty(), "expected packed windows");
        let origin = spans[0].start_sample;
        let limit = spans.last().expect("spans").end_sample;
        let mut covered_to = origin;
        for window in windows {
            let duration = window.end_sample.saturating_sub(window.start_sample);
            assert!(
                duration <= max_samples,
                "window {window:?} duration {duration} exceeds {max_samples}"
            );
            assert!(
                window.start_sample <= covered_to,
                "packed coverage gap before {window:?} (covered_to={covered_to})"
            );
            covered_to = covered_to.max(window.end_sample);
        }
        assert_eq!(
            covered_to, limit,
            "packed windows dropped samples before processed end {limit}"
        );
    }

    #[test]
    fn packed_windows_never_exceed_zero_margin_ceiling_with_overlap() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 30.0;
        options.overlap_seconds = 0.5;
        options.min_chunk_seconds = 1.0;
        options.padding_seconds = 0.0;
        let rate = 16_000u32;
        let cap = 30 * rate as usize;
        let spans = vec![
            LongFormVadSlice {
                start_sample: 0,
                end_sample: cap,
            },
            LongFormVadSlice {
                start_sample: cap,
                end_sample: cap * 2,
            },
            LongFormVadSlice {
                start_sample: cap * 2,
                end_sample: cap * 3,
            },
        ];
        let windows = pack_processed_spans_into_windows(
            &spans,
            rate,
            &options,
            &[],
            &TimelineMap::identity(),
        );
        let max_samples = executor_window_limit_samples(
            options.max_chunk_seconds,
            NonZeroU32::new(rate).unwrap(),
        )
        .unwrap();
        assert_eq!(max_samples, 480_000);
        assert_packed_windows_cover_spans(&windows, &spans, max_samples);
        for pair in windows.windows(2) {
            assert!(
                pair[1].start_sample < pair[0].end_sample,
                "configured overlap must still rewind the next window: {windows:#?}"
            );
        }
    }

    #[test]
    fn packed_windows_apply_configured_overlap_not_forced_cut_widening() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 30.0;
        options.overlap_seconds = 0.5;
        options.min_chunk_seconds = 1.0;
        let rate = 16_000u32;
        let cap = 30 * rate as usize;
        let spans = vec![
            LongFormVadSlice {
                start_sample: 0,
                end_sample: cap,
            },
            LongFormVadSlice {
                start_sample: cap,
                end_sample: cap * 2,
            },
        ];
        let windows = pack_processed_spans_into_windows(
            &spans,
            rate,
            &options,
            &[],
            &TimelineMap::identity(),
        );
        assert!(windows.len() >= 2, "{windows:#?}");
        let overlap = windows[0]
            .end_sample
            .saturating_sub(windows[1].start_sample);
        assert_eq!(
            overlap,
            rate as usize / 2,
            "packed overlap must stay at the configured 0.5s, got {overlap} ({windows:#?})"
        );
    }

    struct CeilingFilledVad {
        total_samples: usize,
        rate: u32,
    }

    impl LongFormVadProvider for CeilingFilledVad {
        fn compute_speech_slices(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
        ) -> Result<Vec<LongFormVadSlice>, String> {
            let dropped = ((2.91 * self.rate as f32).round() as usize).min(self.total_samples);
            let gap = dropped / 10;
            let remainder_gap = dropped - gap * 10;
            let kept = self.total_samples.saturating_sub(dropped);
            let full = self.rate as usize * 30;
            let mut spans = Vec::new();
            let mut cursor = 0usize;
            let mut remaining = kept;
            let mut gaps_left = 10usize;
            while remaining > 0 {
                let take = remaining.min(full);
                spans.push(LongFormVadSlice {
                    start_sample: cursor,
                    end_sample: cursor + take,
                });
                cursor += take;
                remaining -= take;
                if remaining > 0 && gaps_left > 0 {
                    let this_gap = gap + if gaps_left == 1 { remainder_gap } else { 0 };
                    cursor += this_gap;
                    gaps_left -= 1;
                }
            }
            Ok(spans)
        }
    }

    #[test]
    fn auto_packed_plan_stays_inside_executor_ceiling_on_holey_speech() {
        let sample_rate_hz = 16_000u32;
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 30.0;
        options.overlap_seconds = 0.5;
        options.padding_seconds = 0.0;
        let total_samples = (265.45 * sample_rate_hz as f32).round() as usize;
        let vad = CeilingFilledVad {
            total_samples,
            rate: sample_rate_hz,
        };
        let spans = vad
            .compute_speech_slices(&[], sample_rate_hz, &options)
            .expect("ceiling-filled spans");
        let mut samples = vec![0.0_f32; total_samples];
        let voiced = tone(total_samples);
        for span in &spans {
            samples[span.start_sample..span.end_sample]
                .copy_from_slice(&voiced[span.start_sample..span.end_sample]);
        }
        let mut processed_spans = Vec::new();
        let mut cursor = 0usize;
        for span in &spans {
            let len = span.end_sample.saturating_sub(span.start_sample);
            processed_spans.push(LongFormVadSlice {
                start_sample: cursor,
                end_sample: cursor + len,
            });
            cursor += len;
        }
        let packed_windows = pack_processed_spans_into_windows(
            &processed_spans,
            sample_rate_hz,
            &options,
            &samples,
            &TimelineMap::identity(),
        );
        let max_samples = executor_window_limit_samples(
            options.max_chunk_seconds,
            NonZeroU32::new(sample_rate_hz).unwrap(),
        )
        .unwrap();
        assert_packed_windows_cover_spans(&packed_windows, &processed_spans, max_samples);

        let plan = plan_longform_slices(&samples, sample_rate_hz, &options, Some(&vad)).unwrap();
        assert!(
            plan.stats
                .provenance
                .iter()
                .any(|entry| entry.contains("core.longform.auto.selected:vad-")),
            "non-EnergyLike VAD must win Auto, got {:?}",
            plan.stats.provenance
        );
        assert_plan_respects_executor_ceiling(&plan, &options);
    }

    #[test]
    fn plan_longform_slices_tenth_second_ceiling_matches_envelope_for_fixed_and_packed() {
        let sample_rate_hz = 16_000u32;
        let limit =
            executor_window_limit_samples(0.1, NonZeroU32::new(sample_rate_hz).unwrap()).unwrap();
        assert_eq!(limit, 1_601);
        assert_eq!(seconds_to_samples(0.1, sample_rate_hz), 1_600);

        let mut fixed = options_with_mode(LongFormMode::Fixed);
        fixed.chunk_seconds = 0.1;
        fixed.max_chunk_seconds = 0.1;
        fixed.min_chunk_seconds = 0.05;
        fixed.overlap_seconds = 0.0;
        fixed.padding_seconds = 0.0;
        let samples = tone(sample_rate_hz as usize);
        let fixed_plan = plan_longform_slices(&samples, sample_rate_hz, &fixed, None).unwrap();
        assert_plan_respects_executor_ceiling(&fixed_plan, &fixed);

        let mut packed = options_with_mode(LongFormMode::Auto);
        packed.chunk_seconds = 0.1;
        packed.max_chunk_seconds = 0.1;
        packed.min_chunk_seconds = 0.05;
        packed.overlap_seconds = 0.0;
        packed.padding_seconds = 0.0;
        let island = sample_rate_hz as usize;
        let mut packed_samples = tone(island);
        packed_samples.extend(vec![0.0; island]);
        packed_samples.extend(tone(island));
        let vad = FixedVadProvider;
        let packed_plan =
            plan_longform_slices(&packed_samples, sample_rate_hz, &packed, Some(&vad)).unwrap();
        assert!(
            packed_plan.processed_audio.is_some(),
            "0.1s Auto+VAD with a silent hole must select a packed plan, got {:?}",
            packed_plan.stats.provenance
        );
        assert_plan_respects_executor_ceiling(&packed_plan, &packed);

        let mut processed = tone(island);
        processed.extend(tone(island));
        let processed_spans = vec![
            LongFormVadSlice {
                start_sample: 0,
                end_sample: island,
            },
            LongFormVadSlice {
                start_sample: island,
                end_sample: island * 2,
            },
        ];
        let packed_windows = pack_processed_spans_into_windows(
            &processed_spans,
            sample_rate_hz,
            &packed,
            &processed,
            &TimelineMap::identity(),
        );
        assert_packed_windows_cover_spans(&packed_windows, &processed_spans, limit);
    }

    #[test]
    fn packed_layout_processed_samples_include_window_overlap_cost() {
        let layout = LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Energy,
                    start_sample: 0,
                    end_sample: 16_000 * 30,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 30,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Energy,
                    start_sample: 16_000 * 30 - 16_000 / 2,
                    end_sample: 16_000 * 40,
                    content_start_sample: 16_000 * 30 - 16_000 / 2,
                    content_end_sample: 16_000 * 40,
                },
            ],
            processed_audio: None,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 20,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 20,
                        end_sample: 16_000 * 40,
                    },
                ],
                seam_samples: 0,
                processed_samples: 16_000 * 40,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        };

        let estimated = estimate_layout_processed_samples(&layout, 16_000 * 40, 16_000, 0.0, 120.0);
        assert_eq!(estimated, 16_000 * 40 + 16_000 / 2);
    }

    #[test]
    fn packed_candidates_do_not_get_implicit_score_bonus() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 1.0;
        options.min_chunk_seconds = 0.5;
        options.padding_seconds = 0.0;
        let slices = vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000,
            content_start_sample: 0,
            content_end_sample: 16_000,
        }];
        let identity_candidate = build_auto_plan_candidate(
            AudioSliceKind::Energy,
            LongFormPlanningLayout {
                slices: slices.clone(),
                processed_audio: None,
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &tone(16_000),
            16_000,
            16_000,
            &options,
        );
        let packed_candidate = build_auto_plan_candidate(
            AudioSliceKind::Energy,
            LongFormPlanningLayout {
                slices,
                processed_audio: Some(tone(16_000)),
                packed_audio_plan: None,
                timeline: TimelineMap::identity(),
                selection_provenance: Vec::new(),
            },
            &tone(16_000),
            16_000,
            16_000,
            &options,
        );
        assert_eq!(
            packed_candidate.processed_samples,
            identity_candidate.processed_samples
        );
        assert_eq!(
            packed_candidate.short_slice_penalty,
            identity_candidate.short_slice_penalty
        );
        assert_eq!(packed_candidate.score, identity_candidate.score);
    }

    fn single_span(samples: &[f32]) -> Vec<LongFormVadSlice> {
        vec![LongFormVadSlice {
            start_sample: 0,
            end_sample: samples.len(),
        }]
    }

    #[test]
    fn vad_force_cut_lands_on_low_energy_dip_not_arithmetic_boundary() {
        let mut options = options_with_mode(LongFormMode::Vad);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 30.0;
        options.overlap_seconds = 0.5;
        options.energy_split_search_seconds = 5.0;
        // 45s of tone with a 1s silent dip at 27s: inside the [25s, 35s] search
        // window but clearly off the 30s arithmetic boundary.
        let mut samples = tone(16_000 * 45);
        for sample in samples.iter_mut().take(16_000 * 28).skip(16_000 * 27) {
            *sample = 0.0;
        }
        let slices =
            plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
        assert!(slices.len() >= 2, "{slices:#?}");
        let cut = slices[0].content_end_sample;
        assert!(
            cut > 16_000 * 27 && cut < 16_000 * 28,
            "cut {cut} did not land on the 27s dip"
        );
        assert!(cut < 16_000 * 29, "cut {cut} landed near the 30s boundary");
        // Genuine pause -> base 0.5s overlap into the next slice.
        assert_eq!(
            slices[1].content_start_sample,
            cut - 16_000 / 2,
            "{slices:#?}"
        );
    }

    #[test]
    fn energy_cut_lands_on_pause_when_chunk_equals_max() {
        let mut options = options_with_mode(LongFormMode::Energy);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 30.0;
        options.overlap_seconds = 0.5;
        options.energy_split_search_seconds = 5.0;
        options.padding_seconds = 0.0;
        let mut samples = tone(16_000 * 45);
        for sample in samples.iter_mut().take(16_000 * 28).skip(16_000 * 27) {
            *sample = 0.0;
        }
        let slices = plan_energy_slices(&samples, 16_000, &options);
        assert!(slices.len() >= 2, "{slices:#?}");
        let cut = slices[0].content_end_sample;
        assert!(
            cut > 16_000 * 27 && cut < 16_000 * 28,
            "cut {cut} did not land on the 27s dip"
        );
    }

    #[test]
    fn energy_short_tail_folds_into_current_window_only_within_ceiling() {
        let mut options = options_with_mode(LongFormMode::Energy);
        options.chunk_seconds = 6.0;
        options.overlap_seconds = 0.25;
        options.min_chunk_seconds = 0.2;
        options.energy_split_search_seconds = 1.0;
        options.padding_seconds = 0.25;
        let mut samples = vec![0.5; 176_160];
        samples[80_000..81_600].fill(0.0);
        // The quiet final frame is still audio. Its midpoint would create a
        // tiny tail even though the overlap makes that window look long enough.
        samples[176_000..].fill(0.1);

        options.max_chunk_seconds = 6.25;
        let merged = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert_plan_respects_executor_ceiling(&merged, &options);
        assert_eq!(merged.slices.len(), 2);
        assert_eq!(merged.slices[0].content_end_sample, 80_800);
        assert_eq!(merged.slices[0].end_sample, 84_800);
        assert_eq!(merged.slices[1].content_start_sample, 76_800);
        assert_eq!(merged.slices[1].start_sample, 76_480);
        assert_eq!(merged.slices[1].end_sample, samples.len());
        assert_eq!(merged.slices[1].content_end_sample, samples.len());

        options.max_chunk_seconds = 6.203125;
        let separate = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert_plan_respects_executor_ceiling(&separate, &options);
        assert_eq!(separate.slices.len(), 3);
        assert_eq!(separate.slices[0], merged.slices[0]);
        assert_eq!(separate.slices[1].content_start_sample, 76_800);
        assert_eq!(separate.slices[1].content_end_sample, 176_025);
        assert_eq!(separate.slices[1].start_sample, 76_788);
        assert_eq!(separate.slices[1].end_sample, 176_037);
        assert_eq!(separate.slices[2].content_start_sample, 172_025);
        assert_eq!(separate.slices[2].start_sample, 168_025);
        assert_eq!(separate.slices[2].end_sample, samples.len());
        assert_eq!(separate.slices[2].content_end_sample, samples.len());
    }

    #[test]
    fn packed_subdivide_lands_on_pause_when_chunk_equals_max() {
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 30.0;
        options.overlap_seconds = 0.5;
        options.energy_split_search_seconds = 5.0;
        options.padding_seconds = 0.0;
        let mut samples = tone(16_000 * 45);
        for sample in samples.iter_mut().take(16_000 * 28).skip(16_000 * 27) {
            *sample = 0.0;
        }
        let spans = single_span(&samples);
        let windows = pack_processed_spans_into_windows(
            &spans,
            16_000,
            &options,
            &samples,
            &TimelineMap::identity(),
        );
        assert!(windows.len() >= 2, "{windows:#?}");
        let cut = windows[0].end_sample;
        assert!(
            cut > 16_000 * 27 && cut < 16_000 * 28,
            "packed subdivide cut {cut} did not land on the 27s dip"
        );
    }

    #[test]
    fn vad_force_cut_grows_past_chunk_toward_pause_within_ceiling() {
        let mut options = options_with_mode(LongFormMode::Vad);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 55.0;
        options.energy_split_search_seconds = 5.0;
        // Pauseless through the 30s target and its window; the first real pause is
        // a 1s dip at 40s, past chunk but under the 55s ceiling.
        let mut samples = tone(16_000 * 60);
        for sample in samples.iter_mut().take(16_000 * 41).skip(16_000 * 40) {
            *sample = 0.0;
        }
        let slices =
            plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
        let cut = slices[0].content_end_sample;
        assert!(
            cut > 16_000 * 40 && cut < 16_000 * 41,
            "expected growth to the 40s pause, got {cut}"
        );
        assert!(
            cut > 16_000 * 30,
            "region should grow past the 30s chunk target"
        );
        assert!(cut < 16_000 * 55, "region must stay under the 55s ceiling");
    }

    #[test]
    fn vad_force_cut_at_ceiling_widens_overlap_when_pauseless() {
        let mut options = options_with_mode(LongFormMode::Vad);
        options.chunk_seconds = 30.0;
        options.max_chunk_seconds = 40.0;
        options.overlap_seconds = 0.5;
        options.energy_split_search_seconds = 5.0;
        // 90s of unbroken tone: no pause anywhere. max_chunk must still bound each
        // slice (proving it is a real ceiling, not the dead parameter it was on
        // this path), and the forced cut widens the overlap.
        let samples = tone(16_000 * 90);
        let slices =
            plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
        assert!(
            slices.len() >= 2,
            "pauseless region must still be split, got {}",
            slices.len()
        );
        let max_chunk_samples = 16_000 * 40;
        for slice in &slices {
            assert!(
                slice.content_duration_samples() <= max_chunk_samples,
                "slice exceeds the ceiling: {slice:?}"
            );
        }
        let overlap = slices[0].content_end_sample - slices[1].content_start_sample;
        assert_eq!(
            overlap, 16_000,
            "forced overlap should widen to 1s, got {overlap}"
        );
        assert!(
            overlap > 16_000 / 2,
            "widened overlap must exceed the 0.5s base"
        );
    }

    #[test]
    fn vad_region_shorter_than_chunk_stays_single_slice() {
        let mut options = options_with_mode(LongFormMode::Vad);
        options.chunk_seconds = 30.0;
        let samples = tone(16_000 * 20);
        let slices =
            plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].content_start_sample, 0);
        assert_eq!(slices[0].content_end_sample, samples.len());
    }

    /// Regression for the mimo-asr/firered-llm "30.2s per-chunk cap" bug: a
    /// `GlobalQuadratic` family whose dedicated executor fails closed at
    /// exactly its declared `max_safe_chunk_seconds` (zero extra margin, the
    /// `mimo_asr` shape) gets `chunk_seconds == max_chunk_seconds == 30.0`
    /// from `apply_encoder_attention_span_longform_safety_policy`. Before the
    /// fix, `plan_fixed_slices` merged any tail shorter than
    /// `min_chunk_seconds` (default 1.0s) straight into the previous 30.0s
    /// chunk with no cap check, so a 30.2s clip (30.0s chunk + a 0.2s tail)
    /// produced a single 30.2s slice -- past the 30.0s executor cap with zero
    /// tolerance. Matrix covers the exact reported duration (30.2s) plus its
    /// neighbors: comfortably under cap (29.9s), exactly at cap (30.0s), and
    /// a case requiring a real second chunk regardless (60.0s).
    #[test]
    fn fixed_mode_never_exceeds_zero_margin_family_chunk_cap() {
        let sample_rate_hz = 16_000u32;
        let max_chunk_seconds = 30.0f32;
        for total_seconds in [29.9f32, 30.0, 30.2, 60.0] {
            let mut options = options_with_mode(LongFormMode::Fixed);
            options.chunk_seconds = max_chunk_seconds;
            options.max_chunk_seconds = max_chunk_seconds;
            let total_samples = (total_seconds * sample_rate_hz as f32).round() as usize;
            let samples = tone(total_samples);
            let plan = plan_longform_slices(&samples, sample_rate_hz, &options, None).unwrap();
            assert_plan_respects_executor_ceiling(&plan, &options);
            // Full coverage must still hold: nothing gets silently dropped by
            // refusing to merge the short tail into the previous chunk.
            assert_eq!(
                plan.slices
                    .last()
                    .expect("non-empty plan")
                    .content_end_sample,
                total_samples,
                "total_seconds={total_seconds}: plan must still cover the full clip"
            );
        }
    }

    /// Same zero-margin family shape, but through `LongFormMode::Auto`'s
    /// multi-candidate selection: a continuous, pause-free 30.2s tone (no
    /// clean silence point for the energy/VAD planners to land on) is exactly
    /// the shape that let the defective `Fixed` candidate look best (full
    /// coverage, single chunk, no wasted overlap) and win selection, handing
    /// the mimo-asr executor an over-cap slice.
    #[test]
    fn auto_mode_never_exceeds_zero_margin_family_chunk_cap_on_pauseless_audio() {
        let sample_rate_hz = 16_000u32;
        let max_chunk_seconds = 30.0f32;
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = max_chunk_seconds;
        options.max_chunk_seconds = max_chunk_seconds;
        let total_samples = (30.2f32 * sample_rate_hz as f32).round() as usize;
        let samples = tone(total_samples);
        let plan = plan_longform_slices(&samples, sample_rate_hz, &options, None).unwrap();
        assert_plan_respects_executor_ceiling(&plan, &options);
        assert_eq!(
            plan.slices
                .last()
                .expect("non-empty plan")
                .content_end_sample,
            total_samples,
            "auto-selected plan must still cover the full clip"
        );
    }

    /// Deterministic stand-in for a far-field meeting recording: a loud talker
    /// near the mic for the first 6s of each minute, a long stretch of quiet
    /// talkers around -50 dBFS, then a genuinely silent tail. The quiet
    /// talkers sit *below* the pipeline's absolute silence floor
    /// (`energy_silence_threshold_db`, -38 dBFS), which is the level profile
    /// of the real 360s meeting that lost 47% of itself to a packed plan.
    fn far_field_speech_below_the_vad_silence_floor(total_seconds: f32) -> Vec<f32> {
        const SAMPLE_RATE: usize = 16_000;
        const BLOCK_SECONDS: usize = 60;
        const LOUD_SECONDS: usize = 6;
        const QUIET_SECONDS: usize = 49;
        const LOUD_AMPLITUDE: f32 = 0.07;
        const QUIET_AMPLITUDE: f32 = 0.0056;
        const SILENCE_AMPLITUDE: f32 = 0.0001;

        let total_samples = (total_seconds * SAMPLE_RATE as f32) as usize;
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        (0..total_samples)
            .map(|index| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let noise = (state >> 40) as f32 / 8_388_608.0 - 1.0;
                let offset = (index / SAMPLE_RATE) % BLOCK_SECONDS;
                let amplitude = if offset < LOUD_SECONDS {
                    LOUD_AMPLITUDE
                } else if offset < LOUD_SECONDS + QUIET_SECONDS {
                    QUIET_AMPLITUDE
                } else {
                    SILENCE_AMPLITUDE
                };
                noise * amplitude
            })
            .collect()
    }

    /// The *old* audible-content test, spelled out here rather than called:
    /// scan a dropped range against the VAD's own absolute silence floor.
    /// Kept as a local definition on purpose -- it is the criterion the guard
    /// must never go back to, so the test owns it and no future "unify the
    /// constants" edit can quietly reconnect the production guard to it.
    fn drops_anything_above_the_vad_silence_floor(
        samples: &[f32],
        dropped: &[(usize, usize)],
        options: &LongFormOptions,
    ) -> bool {
        let floor_linear = 10.0_f32.powf(options.energy_silence_threshold_db / 20.0);
        let window_samples = 16_000 / 2;
        dropped.iter().any(|(start, end)| {
            let mut cursor = *start;
            while cursor < *end {
                let window_end = (cursor + window_samples).min(*end);
                if rms(&samples[cursor..window_end]) > floor_linear {
                    return true;
                }
                cursor = window_end;
            }
            false
        })
    }

    /// The invariant the coverage guard exists for, asserted from both sides.
    ///
    /// The energy VAD elides what falls under `energy_silence_threshold_db`,
    /// so a guard that measures "audible" against that same floor reads its
    /// own input back and can never disagree with it -- a closed loop, not a
    /// mis-tuned constant. This test pins both halves: the legacy floor is
    /// blind to everything this packed candidate throws away (so if someone
    /// re-derives the guard from `energy_silence_threshold_db`, the first
    /// assertion's counterfactual stops holding and the third fails), while
    /// the plan-independent audibility reference sees it and the planner ends
    /// up on a full-coverage layout.
    #[test]
    fn coverage_guard_is_independent_of_the_vad_silence_floor() {
        let samples = far_field_speech_below_the_vad_silence_floor(360.0);
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;

        let packed_layout = plan_packed_energy_layout(&samples, 16_000, &options, &|| false)
            .expect("planning")
            .expect("energy VAD must produce a packed candidate for this profile");
        let (_, dropped) = candidate_kept_and_dropped_ranges(&packed_layout, samples.len());
        let dropped_seconds: f32 = dropped
            .iter()
            .map(|(start, end)| end.saturating_sub(*start) as f32 / 16_000.0)
            .sum();
        assert!(
            dropped_seconds > 60.0,
            "fixture must exercise a large elision, got {dropped_seconds:.1}s"
        );
        assert!(
            !drops_anything_above_the_vad_silence_floor(&samples, &dropped, &options),
            "the VAD's own floor cannot see the {dropped_seconds:.1}s it elided -- \
             that closed loop is what this guard must not depend on"
        );

        let candidate = build_auto_plan_candidate(
            AudioSliceKind::Energy,
            packed_layout,
            &samples,
            samples.len(),
            16_000,
            &options,
        );
        let drop = candidate_drops_audible_content(&candidate, &samples, 16_000)
            .expect("the audibility reference must see sub-floor speech being dropped");
        assert!(
            drop.peak_dbfs < options.energy_silence_threshold_db,
            "the flagged window ({:.1} dBFS) must be one the VAD floor would have cleared",
            drop.peak_dbfs
        );

        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert!(
            plan.processed_audio.is_none(),
            "auto must fall back to a full-coverage layout: {:?}",
            plan.stats.provenance
        );
        assert!(
            plan.stats.provenance.iter().any(|line| line
                .contains("core.longform.auto.disqualified:energy-packed:coverage_dominance")),
            "the disqualification must be visible in provenance: {:?}",
            plan.stats.provenance
        );
    }

    /// The other side of the guard: a normally levelled recording whose pauses
    /// really are room tone must still get the packed layout. The guard is a
    /// content-loss backstop, not a ban on eliding silence -- if this starts
    /// failing, the audibility margin has been tightened into a blanket "never
    /// pack" and the compute saving is gone.
    #[test]
    fn packed_layout_survives_when_the_elided_gaps_are_real_room_tone() {
        const SPEECH_SECONDS: usize = 20;
        const GAP_SECONDS: usize = 25;
        let mut samples = Vec::new();
        for block in 0..4 {
            samples.extend(scaled_tone(16_000 * SPEECH_SECONDS, 1.0));
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (block as u64);
            samples.extend((0..16_000 * GAP_SECONDS).map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // ~-72 dBFS room tone: far under the speech, and far under
                // the audibility reference derived from it.
                ((state >> 40) as f32 / 8_388_608.0 - 1.0) * 0.0004
            }));
        }
        let mut options = options_with_mode(LongFormMode::Auto);
        options.chunk_seconds = 30.0;
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert!(
            plan.processed_audio.is_some(),
            "true room-tone gaps must still be packed out: {:?}",
            plan.stats.provenance
        );
    }

    #[test]
    fn longform_en_zh_fixture_energy_slices_overlap_at_seams() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/longform_en_zh.wav");
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            path,
            "longform seam fixture",
            "longform_en_zh.wav",
        )
        .expect("load fixtures/longform_en_zh.wav");
        let options = LongFormOptions {
            mode: LongFormMode::Energy,
            ..LongFormOptions::default()
        };
        let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
        assert!(
            plan.slices.len() >= 2,
            "69s fixture must slice under the 30s energy window, got {plan:#?}"
        );
        for pair in plan.slices.windows(2) {
            assert!(
                pair[1].content_start_sample < pair[0].content_end_sample,
                "consecutive energy slices must re-read the cut: {pair:#?}"
            );
        }
    }
}
