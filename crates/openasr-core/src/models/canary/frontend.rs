//! Canary and Cohere use the same NeMo filterbank, including the checkpoint's
//! window and mel matrix, pre-emphasis, trailing-frame drop and sample variance.

use crate::ggml_runtime::GgufTensorDataReader;
use crate::models::cohere::frontend::{
    CohereTranscribeFrontendPlan, cohere_transcribe_features_from_prepared_audio,
    load_frontend_plan,
};
use crate::models::ggml_asr_executor::{GgmlAsrPreparedAudioView, GgmlAsrSamplesView};

pub(super) use crate::models::cohere::frontend::{
    CohereTranscribeFrontendError as CanaryFrontendError,
    CohereTranscribeMelFeatures as CanaryFbankFeatures,
};

const SAMPLE_RATE: usize = 16_000;

pub(super) struct CanaryFrontend(CohereTranscribeFrontendPlan);

impl CanaryFrontend {
    pub(super) fn new(reader: &GgufTensorDataReader) -> Result<Self, CanaryFrontendError> {
        load_frontend_plan(reader, 512, 160, 400, SAMPLE_RATE as u32, 128).map(Self)
    }

    pub(super) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        self.0.retained_system_memory_bytes()
    }

    pub(super) fn features_from_samples(
        &self,
        samples: &[f32],
    ) -> Result<CanaryFbankFeatures, CanaryFrontendError> {
        if samples.is_empty() {
            return Err(CanaryFrontendError::InvalidAudioSamples);
        }
        // Pad before pre-emphasis; leave an odd extra sample on the right.
        let mut padded;
        let samples = if samples.len() < SAMPLE_RATE {
            padded = vec![0.0; SAMPLE_RATE];
            let start = (SAMPLE_RATE - samples.len()) / 2;
            padded[start..start + samples.len()].copy_from_slice(samples);
            &padded[..]
        } else {
            samples
        };
        cohere_transcribe_features_from_prepared_audio(
            &GgmlAsrPreparedAudioView {
                sample_rate_hz: SAMPLE_RATE as u32,
                channels: 1,
                samples_f32: GgmlAsrSamplesView::Borrowed(samples),
            },
            &self.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_clip_matches_explicit_one_second_center_padding() {
        let frontend = CanaryFrontend(CohereTranscribeFrontendPlan {
            n_fft: 512,
            hop_length: 160,
            win_length: 400,
            sample_rate_hz: SAMPLE_RATE as u32,
            n_mels: 1,
            window: (0..400).map(|i| i as f32 / 400.0).collect(),
            mel_filters: vec![1.0; 257],
        });
        let mut explicit = vec![0.0; SAMPLE_RATE];
        explicit[7_999] = 1.0;
        let features = frontend.features_from_samples(&[1.0]).unwrap();
        assert_eq!(features.n_frames, 100);
        assert_eq!(features, frontend.features_from_samples(&explicit).unwrap());
        assert!(frontend.features_from_samples(&[]).is_err());
        assert!(frontend.features_from_samples(&[f32::NAN]).is_err());
    }
}
