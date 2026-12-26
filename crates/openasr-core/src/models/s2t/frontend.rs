//! S2T Kaldi-fbank + utterance CMVN frontend.
//!
//! Matches `torchaudio.compliance.kaldi.fbank` as invoked by Hugging Face
//! `Speech2TextFeatureExtractor`: 16 kHz mono float audio scaled to int16
//! magnitude, 25 ms / 10 ms frames, 512-point FFT, 80 HTK/Kaldi mel bins from
//! 20 Hz to Nyquist, Povey window, DC removal, 0.97 pre-emphasis, `snip_edges`,
//! and `log(max(energy, 1.1920929e-7))`. Utterance-level CMVN then normalizes
//! each mel bin across frames (zero mean, population std `ddof=0`).

#![allow(dead_code)]

use crate::models::kaldi_fbank::{
    KaldiFbankConfig, KaldiFbankError, KaldiFbankFrontend, KaldiWindowKind,
};

use super::runtime_contract::{
    S2T_FFT_SIZE, S2T_FRAME_LENGTH_MS, S2T_FRAME_SHIFT_MS, S2T_N_MELS, S2T_SAMPLE_RATE_HZ,
};

const SAMPLES_PER_MS: usize = (S2T_SAMPLE_RATE_HZ as usize) / 1_000;
const FRAME_LENGTH_SAMPLES: usize = S2T_FRAME_LENGTH_MS as usize * SAMPLES_PER_MS;
const FRAME_SHIFT_SAMPLES: usize = S2T_FRAME_SHIFT_MS as usize * SAMPLES_PER_MS;
const MEL_LOW_HZ: f32 = 20.0;
const MEL_HIGH_HZ: f32 = 8_000.0;
const PREEMPH_COEFF: f32 = 0.97;
const INPUT_SCALE: f32 = 32_768.0;
const LOG_ENERGY_FLOOR: f32 = 1.192_092_9e-7;

const S2T_FBANK_CONFIG: KaldiFbankConfig = KaldiFbankConfig {
    sample_rate_hz: S2T_SAMPLE_RATE_HZ,
    frame_length: FRAME_LENGTH_SAMPLES,
    frame_shift: FRAME_SHIFT_SAMPLES,
    fft_size: S2T_FFT_SIZE,
    num_mel_bins: S2T_N_MELS,
    mel_low_hz: MEL_LOW_HZ,
    mel_high_hz: MEL_HIGH_HZ,
    preemph_coeff: PREEMPH_COEFF,
    input_scale: INPUT_SCALE,
    log_energy_floor: LOG_ENERGY_FLOOR,
    window: KaldiWindowKind::Povey,
};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct S2tFbankFeatures {
    /// Row-major `[n_frames][n_mels]`, CMVN applied.
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub n_mels: usize,
}

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub(crate) enum S2tFrontendError {
    #[error("s2t frontend requires finite 16 kHz mono f32 audio")]
    UnsupportedAudio,
    #[error("s2t frontend produced no fbank frames from {samples} samples")]
    NoFrames { samples: usize },
    #[error("s2t frontend CMVN invariant failed: {reason}")]
    Cmvn { reason: String },
}

impl From<KaldiFbankError> for S2tFrontendError {
    fn from(error: KaldiFbankError) -> Self {
        match error {
            KaldiFbankError::UnsupportedAudio => Self::UnsupportedAudio,
            KaldiFbankError::NoFrames { samples } => Self::NoFrames { samples },
        }
    }
}

pub(crate) struct S2tFrontend {
    inner: KaldiFbankFrontend,
}

impl std::fmt::Debug for S2tFrontend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("S2tFrontend").finish_non_exhaustive()
    }
}

impl Default for S2tFrontend {
    fn default() -> Self {
        Self::new()
    }
}

impl S2tFrontend {
    pub(crate) fn new() -> Self {
        Self {
            inner: KaldiFbankFrontend::new(S2T_FBANK_CONFIG),
        }
    }

    pub(crate) fn features_from_samples(
        &self,
        samples: &[f32],
    ) -> Result<S2tFbankFeatures, S2tFrontendError> {
        if samples.is_empty() || samples.iter().any(|value| !value.is_finite()) {
            return Err(S2tFrontendError::UnsupportedAudio);
        }
        let raw = self.inner.compute(samples)?;
        apply_utterance_cmvn(raw, samples.len())
    }
}

fn apply_utterance_cmvn(
    raw: crate::models::kaldi_fbank::KaldiFbankFeatures,
    sample_count: usize,
) -> Result<S2tFbankFeatures, S2tFrontendError> {
    if raw.n_frames == 0 {
        return Err(S2tFrontendError::NoFrames {
            samples: sample_count,
        });
    }
    if raw.n_mels == 0 {
        return Err(S2tFrontendError::Cmvn {
            reason: "fbank returned zero mel bins".to_string(),
        });
    }
    let expected_len =
        raw.n_frames
            .checked_mul(raw.n_mels)
            .ok_or_else(|| S2tFrontendError::Cmvn {
                reason: "feature length overflow".to_string(),
            })?;
    if raw.data.len() != expected_len {
        return Err(S2tFrontendError::Cmvn {
            reason: format!(
                "fbank returned {} values, expected {} for {}x{}",
                raw.data.len(),
                expected_len,
                raw.n_frames,
                raw.n_mels
            ),
        });
    }

    let frames = raw.n_frames;
    let mels = raw.n_mels;
    let mut means = vec![0.0_f64; mels];
    for frame in raw.data.chunks_exact(mels) {
        for (mean, value) in means.iter_mut().zip(frame) {
            if !value.is_finite() {
                return Err(S2tFrontendError::Cmvn {
                    reason: "fbank produced a non-finite value".to_string(),
                });
            }
            *mean += f64::from(*value);
        }
    }
    let frame_count_f64 = frames as f64;
    for mean in &mut means {
        *mean /= frame_count_f64;
    }

    let mut variances = vec![0.0_f64; mels];
    for frame in raw.data.chunks_exact(mels) {
        for ((variance, mean), value) in variances.iter_mut().zip(&means).zip(frame) {
            let delta = f64::from(*value) - *mean;
            *variance += delta * delta;
        }
    }
    let mut stddevs = vec![0.0_f64; mels];
    for (stddev, variance) in stddevs.iter_mut().zip(&mut variances) {
        *variance /= frame_count_f64;
        if !variance.is_finite() || *variance <= 0.0 {
            return Err(S2tFrontendError::Cmvn {
                reason: format!("non-positive or non-finite mel variance {variance}"),
            });
        }
        let value = variance.sqrt();
        if !value.is_finite() || value <= 0.0 {
            return Err(S2tFrontendError::Cmvn {
                reason: format!("invalid mel stddev {value}"),
            });
        }
        *stddev = value;
    }

    let mut data = vec![0.0_f32; raw.data.len()];
    for (frame_index, frame) in raw.data.chunks_exact(mels).enumerate() {
        for mel_index in 0..mels {
            let normalized =
                ((f64::from(frame[mel_index]) - means[mel_index]) / stddevs[mel_index]) as f32;
            if !normalized.is_finite() {
                return Err(S2tFrontendError::Cmvn {
                    reason: format!(
                        "non-finite normalized value at frame {frame_index} mel {mel_index}"
                    ),
                });
            }
            data[frame_index * mels + mel_index] = normalized;
        }
    }

    // Verify the CMVN postcondition per mel bin; f32 storage keeps the mean
    // within rounding error of zero and the population std within rounding
    // error of one.
    let mut check_means = vec![0.0_f64; mels];
    for frame in data.chunks_exact(mels) {
        for (sum, value) in check_means.iter_mut().zip(frame) {
            *sum += f64::from(*value);
        }
    }
    for (mel_index, sum) in check_means.iter_mut().enumerate() {
        let mean = *sum / frame_count_f64;
        if !mean.is_finite() || mean.abs() > 1.0e-4 {
            return Err(S2tFrontendError::Cmvn {
                reason: format!("mel {mel_index} normalized mean {mean} is not zero"),
            });
        }
    }
    for mel_index in 0..mels {
        let mut sum_squares = 0.0_f64;
        for frame_index in 0..frames {
            let value = f64::from(data[frame_index * mels + mel_index]);
            sum_squares += value * value;
        }
        let stddev = (sum_squares / frame_count_f64).sqrt();
        if !stddev.is_finite() || (stddev - 1.0).abs() > 1.0e-4 {
            return Err(S2tFrontendError::Cmvn {
                reason: format!("mel {mel_index} normalized stddev {stddev} is not one"),
            });
        }
    }

    Ok(S2tFbankFeatures {
        data,
        n_frames: frames,
        n_mels: mels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(samples: usize, frequency_hz: f32) -> Vec<f32> {
        (0..samples)
            .map(|index| {
                let t = index as f32 / S2T_SAMPLE_RATE_HZ as f32;
                0.4 * (2.0 * std::f32::consts::PI * frequency_hz * t).sin()
            })
            .collect()
    }

    #[test]
    fn produces_expected_shape_and_cmvn_statistics() {
        let samples = sine_wave(16_000, 440.0);
        let features = S2tFrontend::new()
            .features_from_samples(&samples)
            .expect("fbank + cmvn");
        assert_eq!(features.n_mels, 80);
        // 1 + (16000 - 400) / 160 = 98 frames.
        assert_eq!(features.n_frames, 98);
        assert_eq!(features.data.len(), 98 * 80);
        assert!(features.data.iter().all(|value| value.is_finite()));
        for mel in 0..80 {
            let mut mean = 0.0_f64;
            let mut variance = 0.0_f64;
            for frame in 0..features.n_frames {
                mean += f64::from(features.data[frame * 80 + mel]);
            }
            mean /= features.n_frames as f64;
            for frame in 0..features.n_frames {
                let delta = f64::from(features.data[frame * 80 + mel]) - mean;
                variance += delta * delta;
            }
            let stddev = (variance / features.n_frames as f64).sqrt();
            assert!(mean.abs() < 1e-5, "mel {mel} mean {mean}");
            assert!((stddev - 1.0).abs() < 1e-5, "mel {mel} std {stddev}");
        }
    }

    #[test]
    fn snip_edges_frame_count_matches_official_geometry() {
        // 93680 samples (the shared LibriSpeech clip) -> 584 mel frames.
        let samples = sine_wave(93_680, 220.0);
        let features = S2tFrontend::new()
            .features_from_samples(&samples)
            .expect("fbank + cmvn");
        assert_eq!(features.n_frames, 584);
        assert_eq!(features.data.len(), 584 * 80);
    }

    #[test]
    fn rejects_non_finite_and_empty_audio() {
        let frontend = S2tFrontend::new();
        assert_eq!(
            frontend.features_from_samples(&[]),
            Err(S2tFrontendError::UnsupportedAudio)
        );
        let mut samples = sine_wave(1_600, 440.0);
        samples[10] = f32::NAN;
        assert_eq!(
            frontend.features_from_samples(&samples),
            Err(S2tFrontendError::UnsupportedAudio)
        );
        samples[10] = f32::INFINITY;
        assert_eq!(
            frontend.features_from_samples(&samples),
            Err(S2tFrontendError::UnsupportedAudio)
        );
    }

    #[test]
    fn rejects_audio_too_short_for_one_frame() {
        let samples = sine_wave(399, 440.0);
        assert_eq!(
            S2tFrontend::new().features_from_samples(&samples),
            Err(S2tFrontendError::NoFrames { samples: 399 })
        );
    }

    #[test]
    fn rejects_zero_variance_audio_with_cmvn_error() {
        // A DC signal yields identical log-mel floor values across every frame,
        // so utterance CMVN would divide by zero.
        let samples = vec![0.0_f32; 16_000];
        let error = S2tFrontend::new()
            .features_from_samples(&samples)
            .expect_err("zero variance must fail closed");
        assert!(matches!(error, S2tFrontendError::Cmvn { .. }));
    }
}
