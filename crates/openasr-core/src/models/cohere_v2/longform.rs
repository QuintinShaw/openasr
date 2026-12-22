use crate::longform::{
    AudioSlice, AudioSliceKind, LongFormMode, LongFormOptions, LongFormSliceError,
    LongFormSlicePlan, LongFormSliceStats, TimelineMap,
};

const SAMPLE_RATE_HZ: u32 = 16_000;
pub(crate) const MAX_CLIP_SECONDS: f32 = 35.0;
const MAX_CLIP_SAMPLES: usize = MAX_CLIP_SECONDS as usize * SAMPLE_RATE_HZ as usize;
const SPLIT_SEARCH_SAMPLES: usize = 5 * SAMPLE_RATE_HZ as usize;
const ENERGY_WINDOW_SAMPLES: usize = 1_600;

pub(crate) const DEFAULT_FILE_POLICY: crate::arch::DefaultFilePolicy =
    crate::arch::DefaultFilePolicy::Fixed {
        provenance: "core.native.longform.policy:cohere-v2-official-file",
        options: default_file_longform_options,
        plan: plan_default_file_slices,
    };

fn default_file_longform_options(sample_count: usize) -> LongFormOptions {
    LongFormOptions {
        mode: if sample_count > MAX_CLIP_SAMPLES {
            LongFormMode::Energy
        } else {
            LongFormMode::Off
        },
        chunk_seconds: MAX_CLIP_SECONDS,
        max_chunk_seconds: MAX_CLIP_SECONDS,
        overlap_seconds: 0.0,
        padding_seconds: 0.0,
        carry_prompt_across_slices: false,
        ..LongFormOptions::default()
    }
}

/// Matches the pinned Cohere processor's energy split on prepared mono 16 kHz
/// PCM. The five-second search context never becomes decode overlap.
fn plan_default_file_slices(
    samples: &[f32],
    canceled: &dyn Fn() -> bool,
) -> Result<LongFormSlicePlan, LongFormSliceError> {
    let mut start = 0;
    let mut slices = Vec::new();
    while start < samples.len() {
        if canceled() {
            return Err(LongFormSliceError::Canceled);
        }
        let hard_end = start.saturating_add(MAX_CLIP_SAMPLES).min(samples.len());
        let end = if hard_end == samples.len() {
            hard_end
        } else {
            let search_start = hard_end - SPLIT_SEARCH_SAMPLES;
            let mut min_energy = f32::INFINITY;
            let mut split = search_start;
            // The upstream Python range excludes the last complete frame when
            // its start equals search_end - frame_size. A strict comparison
            // also preserves its first-window tie break.
            for offset in
                (search_start..hard_end - ENERGY_WINDOW_SAMPLES).step_by(ENERGY_WINDOW_SAMPLES)
            {
                let window = &samples[offset..offset + ENERGY_WINDOW_SAMPLES];
                let energy = (window.iter().map(|sample| sample * sample).sum::<f32>()
                    / ENERGY_WINDOW_SAMPLES as f32)
                    .sqrt();
                if energy < min_energy {
                    min_energy = energy;
                    split = offset;
                }
            }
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
        start = end;
    }
    Ok(LongFormSlicePlan {
        sample_rate_hz: SAMPLE_RATE_HZ,
        total_samples: samples.len(),
        stats: LongFormSliceStats {
            chunk_count: slices.len(),
            ..LongFormSliceStats::default()
        },
        slices,
        processed_audio: None,
        timeline: TimelineMap::identity(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_file_threshold_is_sample_exact() {
        for samples in [30 * SAMPLE_RATE_HZ as usize, MAX_CLIP_SAMPLES] {
            assert_eq!(
                default_file_longform_options(samples).mode,
                LongFormMode::Off
            );
        }
        assert_eq!(
            default_file_longform_options(MAX_CLIP_SAMPLES + 1).mode,
            LongFormMode::Energy
        );
    }

    #[test]
    fn official_file_split_uses_first_complete_frame_start_and_keeps_all_samples() {
        let mut samples = vec![0.5; MAX_CLIP_SAMPLES + 1];
        let search_start = MAX_CLIP_SAMPLES - SPLIT_SEARCH_SAMPLES;
        let expected_cut = search_start + 3 * ENERGY_WINDOW_SAMPLES;
        for offset in [expected_cut, expected_cut + ENERGY_WINDOW_SAMPLES] {
            samples[offset..offset + ENERGY_WINDOW_SAMPLES].fill(0.2);
        }
        // Strict upper bound excludes this quieter final frame.
        samples[MAX_CLIP_SAMPLES - ENERGY_WINDOW_SAMPLES..MAX_CLIP_SAMPLES].fill(0.0);
        let plan = plan_default_file_slices(&samples, &|| false).unwrap();
        assert!(plan.processed_audio.is_none());
        assert_eq!(plan.timeline, TimelineMap::identity());
        assert_eq!(plan.stats.chunk_count, 2);
        assert_eq!(
            plan.slices
                .iter()
                .map(|slice| (
                    slice.start_sample,
                    slice.end_sample,
                    slice.content_start_sample,
                    slice.content_end_sample
                ))
                .collect::<Vec<_>>(),
            vec![
                (0, expected_cut, 0, expected_cut),
                (expected_cut, samples.len(), expected_cut, samples.len())
            ],
        );
        assert_eq!(
            plan_default_file_slices(&samples, &|| true).unwrap_err(),
            LongFormSliceError::Canceled
        );
    }
}
