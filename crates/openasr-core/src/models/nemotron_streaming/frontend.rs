//! Nemotron's streaming frontend has no utterance normalization. Only the
//! initial chunk has centered zero padding. Later windows include FFT context.
use super::framing::{HALF_FFT, HALF_WINDOW, HOP, Window};
use crate::models::audio_frontend::{
    PadMode, StftError, StftFramer, center_embed_window,
    mel::{FilterbankConfig, MelPointOrder, MelScale, filterbank},
};

const FFT: usize = HALF_FFT * 2;
const WIN: usize = HALF_WINDOW * 2;
const MELS: usize = 128;

pub(crate) struct Frontend {
    stft: StftFramer,
    // Each triangular filter spans only a handful of adjacent bins.
    filters: Vec<(usize, Vec<f32>)>,
}

impl Frontend {
    pub(crate) fn new() -> Self {
        let hann: Vec<_> = (0..WIN)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (WIN - 1) as f32).cos())
            .collect();
        let stft = StftFramer::new(
            FFT,
            WIN,
            HOP,
            PadMode::ZeroCenter,
            center_embed_window(&hann, FFT),
        );
        let dense = filterbank(FilterbankConfig {
            scale: MelScale::SlaneyF64Espnet,
            sample_rate_hz: 16000.,
            n_fft: FFT,
            n_mels: MELS,
            fmin: 0.,
            fmax: 8000.,
            mel_point_order: MelPointOrder::SpanTimesIndexFirst,
        });
        let filters = dense
            .chunks_exact(stft.n_fft_bins())
            .map(|row| {
                let start = row.iter().position(|&v| v != 0.).unwrap_or(0);
                let end = row.iter().rposition(|&v| v != 0.).map_or(0, |i| i + 1);
                (start, row[start..end].to_vec())
            })
            .collect();
        Self { stft, filters }
    }

    pub(crate) fn extract(&self, window: Window<'_>) -> Result<Vec<f32>, StftError> {
        let mut previous = 0.;
        let mut signal: Vec<f32> = window
            .pcm
            .iter()
            .map(|&x| {
                let y = x - 0.97 * previous;
                previous = x;
                y
            })
            .collect();
        let power = if window.first {
            self.stft.power_spectrogram(&signal)?
        } else {
            // Extend only after pre-emphasis: the first synthetic zero must
            // not turn into a negative impulse at the end of speech.
            let required = (window.frames - 1) * HOP + FFT;
            if signal.len() < required {
                signal.resize(required, 0.);
            }
            self.stft.power_spectrogram_unpadded(signal)?
        };
        if power.n_frames < window.frames {
            return Err(StftError::TooShort {
                samples: window.pcm.len(),
            });
        }
        let mut result = Vec::with_capacity(window.frames * MELS);
        for frame in power
            .data
            .chunks_exact(power.n_fft_bins)
            .take(window.frames)
        {
            for (offset, weights) in &self.filters {
                let energy: f32 = weights
                    .iter()
                    .zip(&frame[*offset..])
                    .map(|(w, p)| w * p)
                    .sum();
                result.push((energy + 1.0 / 16_777_216.).ln());
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::super::framing::{Cadence, Framer};
    use super::*;
    #[test]
    fn silence_and_chunks() {
        let f = Frontend::new();
        let mut lengths = Vec::new();
        let mut emit = |w: Window<'_>| {
            let y = f.extract(w)?;
            assert!(y.iter().all(|&v| (v + 16.635532).abs() < 1e-5));
            lengths.push(y.len());
            Ok::<_, StftError>(())
        };
        let state = Framer::new(Cadence::new(3).unwrap())
            .push(&vec![0.; 9264], &mut emit)
            .unwrap();
        state.finish(emit).unwrap();
        assert_eq!(lengths, [25 * MELS, 32 * MELS]);
    }
}
