//! Long-form slice planning entry point, public contract, memory gate, and shared windowing primitives.

use thiserror::Error;

use super::duration::executor_window_limit_samples_checked;
use super::options::{LongFormMode, LongFormOptions};
use super::timeline::TimelineMap;

mod auto;
mod modes;
mod packed;

use auto::{log_dropped_audible_regions, plan_auto_slices};
use modes::{plan_energy_slices, plan_fixed_slices, plan_vad_slices};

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
    let processed_audio = if let Some(materialization_plan) = layout.packed_audio_plan.take() {
        check_planning_canceled(canceled)?;
        admit_packed_samples(materialization_plan.processed_samples)
            .map_err(LongFormSlicePlanningError::PackedAudioAdmission)?;
        check_planning_canceled(canceled)?;
        Some(materialize_packed_audio(
            samples,
            &materialization_plan,
            canceled,
        )?)
    } else {
        apply_padding(
            &mut layout.slices,
            total_samples,
            sample_rate_hz,
            options.padding_seconds,
            options.max_chunk_seconds,
        );
        None
    };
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
        processed_audio,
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
        packed_audio_plan: None,
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    }
}

fn layout_uses_packed_timeline(layout: &LongFormPlanningLayout) -> bool {
    layout.packed_audio_plan.is_some()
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
    let max_chunk_samples = max_chunk_samples_with_seconds(max_chunk_seconds, sample_rate_hz);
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

pub(super) fn silence_threshold_linear(options: &LongFormOptions) -> f32 {
    10.0_f32.powf(options.energy_silence_threshold_db / 20.0)
}

fn max_chunk_samples(options: &LongFormOptions, sample_rate_hz: u32) -> usize {
    max_chunk_samples_with_seconds(options.max_chunk_seconds, sample_rate_hz)
}

fn max_chunk_samples_with_seconds(max_chunk_seconds: f32, sample_rate_hz: u32) -> usize {
    executor_window_limit_samples_checked(max_chunk_seconds, sample_rate_hz).max(1)
}

#[cfg(test)]
mod tests;
