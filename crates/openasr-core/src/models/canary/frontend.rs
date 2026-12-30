//! Canary's fixed filterbank geometry and short-clip padding policy.

use super::runtime_contract::{CANARY_FFT_SIZE, CANARY_N_MELS, CANARY_WINDOW_LENGTH};
use crate::audio::nemo_filterbank::{
    NemoFilterbankError, NemoFilterbankPlan, NemoMelFeatures, features_from_prepared_audio,
    load_frontend_plan,
};
use crate::ggml_runtime::GgufTensorDataReader;
use crate::models::ggml_asr_executor::{GgmlAsrPreparedAudioView, GgmlAsrSamplesView};

pub(super) const SAMPLE_RATE_HZ: u32 = 16_000;
pub(super) const HOP_LENGTH: usize = 160;
const MIN_SAMPLES: usize = SAMPLE_RATE_HZ as usize;

pub(super) struct CanaryFrontend(NemoFilterbankPlan);

impl CanaryFrontend {
    pub(super) fn new(reader: &GgufTensorDataReader) -> Result<Self, NemoFilterbankError> {
        load_frontend_plan(
            reader,
            CANARY_FFT_SIZE,
            HOP_LENGTH,
            CANARY_WINDOW_LENGTH,
            SAMPLE_RATE_HZ,
            CANARY_N_MELS,
        )
        .map(Self)
    }

    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.0.retained_system_memory_bytes()
    }

    pub(super) fn features_from_samples(
        &self,
        samples: &[f32],
    ) -> Result<NemoMelFeatures, NemoFilterbankError> {
        if samples.is_empty() {
            return Err(NemoFilterbankError::InvalidAudioSamples);
        }
        // Pad before pre-emphasis; leave an odd extra sample on the right.
        let mut padded;
        let sample_count = padded_sample_count(samples.len());
        let samples = if samples.len() < sample_count {
            padded = vec![0.0; sample_count];
            let start = (sample_count - samples.len()) / 2;
            padded[start..start + samples.len()].copy_from_slice(samples);
            &padded[..]
        } else {
            samples
        };
        features_from_prepared_audio(
            &GgmlAsrPreparedAudioView {
                sample_rate_hz: SAMPLE_RATE_HZ,
                channels: 1,
                samples_f32: GgmlAsrSamplesView::Borrowed(samples),
            },
            &self.0,
        )
    }
}

pub(super) fn padded_sample_count(samples: usize) -> usize {
    samples.max(MIN_SAMPLES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_clip_matches_explicit_one_second_center_padding() {
        let frontend = CanaryFrontend(NemoFilterbankPlan {
            n_fft: CANARY_FFT_SIZE,
            hop_length: HOP_LENGTH,
            win_length: CANARY_WINDOW_LENGTH,
            sample_rate_hz: SAMPLE_RATE_HZ,
            n_mels: 1,
            window: (0..400).map(|i| i as f32 / 400.0).collect(),
            mel_filters: vec![1.0; 257],
        });
        let mut explicit = vec![0.0; MIN_SAMPLES];
        explicit[7_999] = 1.0;
        let features = frontend.features_from_samples(&[1.0]).unwrap();
        assert_eq!(features.n_frames, 100);
        assert_eq!(features, frontend.features_from_samples(&explicit).unwrap());
        assert!(frontend.features_from_samples(&[]).is_err());
        assert!(frontend.features_from_samples(&[f32::NAN]).is_err());
    }
}
