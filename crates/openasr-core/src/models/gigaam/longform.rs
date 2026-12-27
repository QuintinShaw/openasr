use crate::longform::{
    AudioSlice, AudioSliceKind, LongFormMode, LongFormOptions, LongFormSliceError,
    LongFormSlicePlan, LongFormSliceStats, TimelineMap,
};

pub(super) const PROVENANCE: &str = "core.native.longform.policy:gigaam-local-energy";
pub(super) const DEFAULT_FILE_POLICY: crate::arch::DefaultFilePolicy =
    crate::arch::DefaultFilePolicy::Conditional {
        provenance: PROVENANCE,
        matches: |_| true,
        plan,
    };

const RATE: usize = 16_000;
const FRAME: usize = RATE / 10;
const LIMIT: usize = 300;
const SIDE: usize = 20;
const GAP: usize = 7;

// The upstream longform decoder groups speech across gaps up to 700 ms and
// caps groups at 30 s. Without its separate neural VAD, look for valleys
// relative to BOTH neighbours. Never gate quiet speech by absolute level or
// pack distant utterances back into the same bidirectional encoder context.
fn next_length(samples: &[f32], start_sample: usize) -> usize {
    let mut energy = [0.0; LIMIT + SIDE + GAP];
    let frames = (samples.len() / FRAME).min(energy.len());
    for (out, frame) in energy.iter_mut().zip(samples.chunks_exact(FRAME)) {
        *out = frame.iter().map(|x| x * x).sum::<f32>();
    }
    let mean = |frames: &[f32]| frames.iter().sum::<f32>() / frames.len() as f32;
    let mut valley = None;
    for start in SIDE..=frames.saturating_sub(GAP + SIDE).min(LIMIT - GAP / 2) {
        let end = start + GAP;
        let left = mean(&energy[start - SIDE..start]);
        let right = mean(&energy[end..end + SIDE]);
        let gap = mean(&energy[start..end]);
        // At least 10 dB below the quieter side and 26 dB below the louder.
        if gap * 10.0 < left.min(right) && gap * 400.0 < left.max(right) {
            let (_, last) = valley.get_or_insert((start, start));
            *last = start;
        } else if valley.is_some() {
            break;
        }
    }
    if let Some((first, last)) = valley {
        // A change in background level can end the pause well before the
        // next onset. Move past the valley only if the 200 ms pre-roll fits
        // beyond the valley; keep all intervening PCM in the first decode.
        let right = last + GAP;
        let level = mean(&energy[right..right + SIDE]);
        let onset = (right..right + SIDE)
            .find(|&i| energy[i] * 10.0 >= level)
            .unwrap_or(right);
        let padding = 2;
        let cut = if onset - right > padding {
            // Refine a delayed onset on the file's 40 ms encoder grid. The
            // coarse frames restart at each seam, so using their phase here
            // would shift the next utterance's entire receptive field.
            const STEP: usize = RATE / 25;
            let earliest = start_sample + (right + padding) * FRAME;
            let aligned = earliest.next_multiple_of(STEP) - start_sample;
            let refined = samples[aligned..(right + SIDE) * FRAME]
                .chunks_exact(STEP)
                .position(|frame| {
                    let energy = frame.iter().map(|x| x * x).sum::<f32>();
                    energy * 10.0 / STEP as f32 >= level / FRAME as f32
                })
                .map_or(onset * FRAME, |index| aligned + index * STEP);
            refined - padding * FRAME
        } else {
            // A sustained transition to digital silence is a clean seam.
            // Only use it inside an already confirmed pause, with padding
            // on both sides. A zero run alone never creates a new slice.
            let mut zeros = 0;
            let mut midpoint = first * FRAME + GAP * FRAME / 2;
            for (index, &sample) in samples[first * FRAME..right * FRAME].iter().enumerate() {
                zeros = if sample == 0.0 { zeros + 1 } else { 0 };
                if zeros == FRAME {
                    let seam = first * FRAME + index + 1 - FRAME;
                    if ((first + padding) * FRAME..=(right - padding) * FRAME).contains(&seam) {
                        midpoint = seam;
                        break;
                    }
                }
            }
            midpoint
        };
        // The midpoint of an odd-sized window can exceed the frame limit.
        return cut.min(LIMIT * FRAME);
    }
    if samples.len() <= LIMIT * FRAME {
        return samples.len();
    }
    // Continuous speech: prefer a low-energy cut in the last five seconds,
    // leaving at least two seconds for the next decode.
    let last = LIMIT.min(frames - SIDE);
    let mut best = last - 1;
    for index in LIMIT - 50..last {
        if energy[index] < energy[best] {
            best = index;
        }
    }
    best * FRAME + FRAME / 2
}

fn plan(
    samples: &[f32],
    canceled: &dyn Fn() -> bool,
) -> Result<Option<(LongFormOptions, LongFormSlicePlan)>, LongFormSliceError> {
    let mut slices = Vec::new();
    let mut start = 0;
    while start < samples.len() {
        if canceled() {
            return Err(LongFormSliceError::Canceled);
        }
        let end = start + next_length(&samples[start..], start);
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
    let options = LongFormOptions {
        mode: LongFormMode::Energy,
        chunk_seconds: 30.0,
        max_chunk_seconds: 30.0,
        overlap_seconds: 0.0,
        padding_seconds: 0.0,
        carry_prompt_across_slices: false,
        ..LongFormOptions::default()
    };
    let plan = LongFormSlicePlan {
        sample_rate_hz: RATE as u32,
        total_samples: samples.len(),
        stats: LongFormSliceStats {
            chunk_count: slices.len(),
            ..LongFormSliceStats::default()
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
    fn quiet_utterances_between_loud_neighbours_get_independent_decodes() {
        let mut pcm = Vec::new();
        for level in [0.1, 0.0005, 0.1, 0.0005] {
            pcm.extend(std::iter::repeat_n(level, 8 * RATE));
            pcm.extend(std::iter::repeat_n(0.00001, RATE));
        }
        let (_, plan) = plan(&pcm, &|| false).unwrap().unwrap();
        assert_eq!(plan.slices.len(), 4);
        for (i, slice) in plan.slices.iter().enumerate() {
            assert!(slice.start_sample <= i * 9 * RATE);
            assert!(((i * 9 + 8) * RATE..=(i + 1) * 9 * RATE).contains(&slice.end_sample));
        }
    }

    #[test]
    fn odd_gap_midpoint_cannot_exceed_the_sample_limit() {
        let mut pcm = vec![0.1; 324 * FRAME];
        pcm[297 * FRAME..304 * FRAME].fill(0.0);
        let (_, plan) = plan(&pcm, &|| false).unwrap().unwrap();
        assert_eq!(plan.slices.len(), 2);
        assert_eq!(plan.slices[0].end_sample, 480_000);
        assert_eq!(plan.slices[1].start_sample, 480_000);
        assert_eq!(plan.slices[1].end_sample, pcm.len());
    }

    #[test]
    fn a_noise_floor_change_before_quiet_speech_preserves_pre_roll() {
        let mut pcm = vec![0.003; 10 * RATE];
        pcm[4 * RATE..5 * RATE].fill(0.0);
        pcm[5 * RATE..6 * RATE].fill(0.0002);
        pcm[6 * RATE..].fill(0.001);
        // An earlier off-grid seam must not move the detected onset.
        for start in [0, 1, 3 * RATE / 100, FRAME - 1] {
            let cut = start + next_length(&pcm[start..], start);
            assert_eq!(cut, 6 * RATE - 2 * FRAME);
        }
    }

    #[test]
    fn sustained_digital_silence_refines_a_pause_without_cutting_short_dropouts() {
        let mut pcm = vec![0.1; 10 * RATE];
        pcm[4 * RATE..6 * RATE].fill(0.0001);
        let seam = 5 * RATE + 17;
        pcm[seam..seam + FRAME].fill(0.0);
        assert_eq!(next_length(&pcm, 0), seam);
        pcm[4 * RATE..6 * RATE].fill(0.1);
        pcm[seam..seam + FRAME].fill(0.0);
        assert_eq!(next_length(&pcm, 0), pcm.len());
    }

    #[test]
    fn continuous_audio_is_bounded_and_lossless_even_with_partial_frames() {
        let pcm = vec![0.01; 60 * RATE + 1];
        assert_eq!(plan(&pcm, &|| true), Err(LongFormSliceError::Canceled));
        let (_, plan) = plan(&pcm, &|| false).unwrap().unwrap();
        let mut cursor = 0;
        for slice in plan.slices {
            assert_eq!(slice.start_sample, cursor);
            assert!((1..=30 * RATE).contains(&(slice.end_sample - cursor)));
            cursor = slice.end_sample;
        }
        assert_eq!(cursor, pcm.len());
    }
}
