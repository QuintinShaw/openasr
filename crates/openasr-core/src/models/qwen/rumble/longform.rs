//! Rumble can omit a leading utterance when a joined recording switches
//! languages. Keep strong recording discontinuities out of the same prompt.
//! Continuous audio and user-selected long-form policies use the normal planner.

use crate::longform::{
    AudioSlice, AudioSliceKind, LongFormMode, LongFormOptions, LongFormSliceError,
    LongFormSlicePlan, LongFormSliceStats, TimelineMap,
};

const RATE: usize = 16_000;
const MS: usize = RATE / 1000;
const MIN_CLIP: usize = 4 * RATE;

fn joins(samples: &[f32], canceled: &dyn Fn() -> bool) -> Result<Vec<usize>, LongFormSliceError> {
    // Rolling 10 ms mean squares at a 1 ms hop. A quiet syllable alone
    // is not a boundary. Require two different kinds of edit in the
    // recording: sustained digital silence and an abrupt (>30 dB)
    // transition to a different, nonzero background level. Repeated
    // pauses or mic mutes alone should never replace the Auto planner.
    let mut digital_gap = false;
    let mut level_change = false;
    let mut history = [0.0_f64; 20];
    let mut recent = 0.0;
    let mut previous = 0.0;
    let mut quiet = 0;
    let mut cuts = Vec::new();
    let mut start = 0;
    for (i, block) in samples.chunks_exact(MS).enumerate() {
        if i % 1000 == 0 && canceled() {
            return Err(LongFormSliceError::Canceled);
        }
        let energy = block.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / (10 * MS) as f64;
        let mid = history[(i + 10) % 20];
        previous += mid - history[i % 20];
        recent += energy - mid;
        history[i % 20] = energy;
        if i < 19 {
            continue;
        }
        quiet = if recent < 1e-9 { quiet + 1 } else { 0 };
        let gap = quiet == 31;
        let cut = if gap {
            (i + 1 - 40) * MS
        } else if previous > 3.16e-4
            && (1e-9..3.16e-6).contains(&recent)
            && recent * 1000.0 < previous
            && history.iter().all(|&v| v > 0.0)
        {
            (i + 1 - 10) * MS
        } else {
            continue;
        };
        if cut >= start + MIN_CLIP && samples.len() - cut >= MIN_CLIP {
            digital_gap |= gap;
            level_change |= !gap;
            cuts.push(cut);
            start = cut;
        }
    }
    if !digital_gap || !level_change {
        cuts.clear();
    }
    Ok(cuts)
}

pub(crate) fn plan_joined_audio(
    samples: &[f32],
    canceled: &dyn Fn() -> bool,
) -> Result<Option<(LongFormOptions, LongFormSlicePlan)>, LongFormSliceError> {
    let cuts = joins(samples, canceled)?;
    if cuts.is_empty() {
        return Ok(None);
    }
    let options = LongFormOptions {
        mode: LongFormMode::Energy,
        max_chunk_seconds: crate::arch::DEFAULT_ENCODER_CHUNK_SECONDS,
        overlap_seconds: 0.0,
        padding_seconds: 0.0,
        carry_prompt_across_slices: false,
        ..Default::default()
    };
    // Only take over if every complete clip fits one decoder window.
    // Leave longer continuous spans to the shared planner and its VAD.
    let mut slices = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for end in cuts.into_iter().chain([samples.len()]) {
        if canceled() {
            return Err(LongFormSliceError::Canceled);
        }
        if end - start > options.max_chunk_seconds as usize * RATE {
            return Ok(None);
        }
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
    let plan = LongFormSlicePlan {
        sample_rate_hz: RATE as u32,
        total_samples: samples.len(),
        stats: LongFormSliceStats {
            chunk_count: slices.len(),
            ..Default::default()
        },
        slices,
        processed_audio: None,
        timeline: TimelineMap::identity(),
    };
    Ok(Some((options, plan)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_audio_keeps_the_shared_plan_and_checks_cancellation() {
        let audio = vec![0.1; 35 * RATE];
        assert!(plan_joined_audio(&audio, &|| false).unwrap().is_none());
        assert!(matches!(
            plan_joined_audio(&audio, &|| true),
            Err(LongFormSliceError::Canceled)
        ));
    }

    #[test]
    fn pauses_alone_do_not_switch_the_recording_policy() {
        let mut audio = vec![0.1; 47 * RATE];
        for (i, block) in audio.chunks_mut(5 * RATE).enumerate() {
            let pause = if i % 2 == 0 { 40 } else { 450 };
            block[..pause * MS].fill(0.0);
        }
        assert!(plan_joined_audio(&audio, &|| false).unwrap().is_none());
        audio.fill(0.1);
        for block in audio.chunks_mut(5 * RATE) {
            block[..12 * MS].fill(0.001);
        }
        assert!(plan_joined_audio(&audio, &|| false).unwrap().is_none());
        audio[39 * RATE..40 * RATE].fill(0.0);
        audio[6 * RATE..39 * RATE].fill(0.1);
        assert!(plan_joined_audio(&audio, &|| false).unwrap().is_none());
    }

    #[test]
    fn joined_audio_preserves_every_sample_and_limits_slice_length() {
        let mut audio = vec![0.2; 39 * RATE];
        audio[7 * RATE..7 * RATE + 12 * MS].fill(0.001);
        audio[26 * RATE..27 * RATE].fill(0.0);
        let (options, plan) = plan_joined_audio(&audio, &|| false).unwrap().unwrap();
        assert!(!options.carry_prompt_across_slices);
        let mut end = 0;
        for (index, slice) in plan.slices.iter().enumerate() {
            assert_eq!(slice.index, index);
            assert_eq!(slice.start_sample, end);
            assert_eq!(slice.content_start_sample, end);
            assert_eq!(slice.end_sample, slice.content_end_sample);
            assert!(slice.end_sample - end <= 30 * RATE);
            end = slice.end_sample;
        }
        assert_eq!(end, audio.len());
        assert_eq!(plan.slices[0].end_sample, 7 * RATE);
        assert_eq!(plan.slices.last().unwrap().start_sample, 26 * RATE);
    }
}
