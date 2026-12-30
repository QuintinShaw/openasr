use super::*;

/// Decode-stage sub-progress for multi-slice long-form (and the single-pass
/// "whole file is one slice" path). Each slice is weighted by sample count;
/// reported value is the **stage** fraction (0..=1 of decode), which the
/// shared reporter folds into cost-weighted overall.
pub(super) struct DecodeProgress {
    pub(super) reporter: ProgressReporter,
    pub(super) total_samples: u64,
    // Atomic so the concurrent slice pipeline can accumulate completed-slice
    // shares from several worker threads at once. Stage-fraction reports are
    // monotonic under the progress registry.
    pub(super) decoded_samples: AtomicU64,
}

impl DecodeProgress {
    pub(super) fn begin(reporter: ProgressReporter, total_samples: u64) -> Self {
        reporter.enter_stage(TranscriptionStage::Decode);
        // Stage fraction only — never publish raw PCM sample counters as
        // completed/total units (UI would show "0/957696", which is internal
        // noise to users). Windows/segments stay on report_units elsewhere.
        reporter.report_fraction(0.0);
        Self {
            reporter,
            total_samples,
            decoded_samples: AtomicU64::new(0),
        }
    }

    /// Mark one slice decoded (or skipped as silent -- silence still consumes
    /// its share of the audio timeline).
    pub(super) fn complete_slice(&self, slice_samples: u64) {
        let decoded = self
            .decoded_samples
            .fetch_add(slice_samples, Ordering::Relaxed)
            .saturating_add(slice_samples);
        let total = self.total_samples.max(1);
        self.reporter
            .report_fraction((decoded as f32 / total as f32).clamp(0.0, 1.0));
    }

    /// The [start, start+span) sub-range of the decode **stage** fraction that
    /// the next slice owns. Token-level interpolation runs inside this window.
    pub(super) fn slice_progress_window(&self, slice_samples: u64) -> SliceProgressWindow {
        let total = (self.total_samples.max(1)) as f32;
        let decoded = self.decoded_samples.load(Ordering::Relaxed);
        let start_ratio = (decoded as f32 / total).clamp(0.0, 1.0);
        let span_ratio = (slice_samples as f32 / total).clamp(0.0, 1.0 - start_ratio);
        SliceProgressWindow {
            start_fraction: start_ratio,
            span_fraction: span_ratio,
        }
    }

    pub(super) fn report_stage_fraction(&self, fraction: f32) {
        self.reporter.report_fraction(fraction);
    }
}

/// A slice's own sub-range of the decode stage fraction (0..=1 of decode).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SliceProgressWindow {
    pub(super) start_fraction: f32,
    pub(super) span_fraction: f32,
}

/// Cap decode-work interpolation below 1.0 of the slice window so
/// `complete_slice` still visibly closes the slice after the last work unit.
pub(super) const DECODE_WORK_PROGRESS_SLICE_SHARE_CAP: f32 = 0.95;

/// Publish at most every Nth work unit, plus the first and final units.
pub(super) const DECODE_WORK_PROGRESS_PUBLISH_STRIDE: usize = 4;

pub(super) fn decode_work_fraction(
    window: SliceProgressWindow,
    completed_work: usize,
    total_work: usize,
) -> f32 {
    let ratio = if total_work == 0 {
        DECODE_WORK_PROGRESS_SLICE_SHARE_CAP
    } else {
        let raw = completed_work as f32 / total_work as f32;
        raw.min(DECODE_WORK_PROGRESS_SLICE_SHARE_CAP)
    };
    window.start_fraction + window.span_fraction * ratio
}

pub(super) fn should_publish_decode_work(completed_work: usize, total_work: usize) -> bool {
    completed_work == 1
        || completed_work == total_work
        || completed_work.is_multiple_of(DECODE_WORK_PROGRESS_PUBLISH_STRIDE)
}

/// Whether the request is likely to run forced alignment (plan includes align
/// weight). Late Auto decisions may still skip; the bar stays monotonic.
pub(super) fn request_may_need_align(request: &TranscriptionRequest) -> bool {
    request.word_timestamps_refine
        || matches!(
            request.timeline_precision,
            crate::subtitle::TimelinePrecisionPolicy::Always
        )
        || request.needs_subtitle_export
        || request.voice_id
        || request.anonymous_diarize
}

pub(super) fn progress_backend_class(intent: &ExecutionIntent) -> ProgressBackendClass {
    match intent {
        ExecutionIntent::CpuOnly | ExecutionIntent::Auto => ProgressBackendClass::AutoOrCpu,
        ExecutionIntent::AcceleratedOnly
        | ExecutionIntent::ConstrainedAcceleratedOnly(_)
        | ExecutionIntent::Exact(_) => ProgressBackendClass::Accelerated,
    }
}

/// Map the resolved ggml backend (after candidate selection) onto progress
/// weight class. Prefer this over intent-only classification once the runtime
/// is known so Auto->Metal/GPU pays accelerated decode weights.
pub(super) fn progress_backend_class_for_resolved(
    backend: GgmlCpuGraphBackend,
) -> ProgressBackendClass {
    match backend {
        GgmlCpuGraphBackend::Cpu => ProgressBackendClass::AutoOrCpu,
        GgmlCpuGraphBackend::Metal | GgmlCpuGraphBackend::Gpu => ProgressBackendClass::Accelerated,
    }
}

/// Map the prepared external segmenter provider onto plan weights. Provisional
/// `Auto` preference is replaced once prepare pins DiariZen vs Segmentation3_0.
pub(super) fn progress_segmenter_kind_for_provider(
    provider: crate::diarize::segment::SegmenterProvider,
) -> ProgressSegmenterKind {
    match provider {
        crate::diarize::segment::SegmenterProvider::DiariZen => ProgressSegmenterKind::DiariZen,
        crate::diarize::segment::SegmenterProvider::Segmentation3_0 => {
            ProgressSegmenterKind::Segmentation3_0
        }
    }
}
