//! NeMo log-mel filterbank and shape oracles for encoders with a three-stage
//! stride-two convolutional stem. Per-model padding and limits stay with callers.

use thiserror::Error;

use crate::capacity::topology::TopologyError;
use crate::ggml_runtime::{GgufTensorDataReadError, GgufTensorDataReader};
use crate::models::audio_frontend::{PadMode, StftError, StftFramer, center_embed_window, mel};
use crate::models::ggml_asr_executor::GgmlAsrPreparedAudioView;

pub(crate) const FE_MEL_FB: &str = "fe.mel_fb";
pub(crate) const FE_WINDOW: &str = "fe.window";
const PREEMPHASIS: f32 = 0.97;
const LOG_EPSILON: f32 = 1.0 / (1_u32 << 24) as f32;
const NORM_EPSILON: f32 = 1e-5;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NemoFilterbankPlan {
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub sample_rate_hz: u32,
    pub n_mels: usize,
    pub window: Vec<f32>,
    pub mel_filters: Vec<f32>,
}

impl NemoFilterbankPlan {
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_vec(&self.window, "NeMo filterbank window")?;
        bytes.add_vec(&self.mel_filters, "NeMo filterbank mel filters")?;
        Ok(bytes.finish())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NemoMelFeatures {
    pub n_frames: usize,
    pub n_mels: usize,
    // Layout: time-major ([frame][mel]) contiguous f32.
    pub data: Vec<f32>,
}

#[derive(Debug, Error)]
pub(crate) enum NemoFilterbankError {
    #[error("NeMo filterbank metadata is unsupported: {reason}")]
    UnsupportedMetadata { reason: String },
    #[error("NeMo filterbank could not read GGUF tensor '{tensor_name}': {source}")]
    TensorRead {
        tensor_name: &'static str,
        #[source]
        source: GgufTensorDataReadError,
    },
    #[error("NeMo filterbank requires non-empty finite mono 16 kHz audio")]
    InvalidAudioSamples,
    #[error("NeMo filterbank frame calculation overflowed")]
    FrameCountOverflow,
}

pub(crate) fn load_frontend_plan(
    reader: &GgufTensorDataReader,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    sample_rate_hz: u32,
    n_mels: usize,
) -> Result<NemoFilterbankPlan, NemoFilterbankError> {
    if hop_length > win_length || win_length > n_fft {
        return Err(NemoFilterbankError::UnsupportedMetadata {
            reason: format!(
                "expected hop_length <= win_length <= n_fft, got {} <= {} <= {}",
                hop_length, win_length, n_fft
            ),
        });
    }
    let expected_fft_bins = n_fft
        .checked_div(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(NemoFilterbankError::FrameCountOverflow)?;
    let mel_filters = reader
        .host_tensor_f32_copy_dequantized_by_name(
            FE_MEL_FB,
            &[expected_fft_bins as u64, n_mels as u64],
        )
        .map_err(|source| NemoFilterbankError::TensorRead {
            tensor_name: FE_MEL_FB,
            source,
        })?;
    let window = reader
        .host_tensor_f32_copy_dequantized_by_name(FE_WINDOW, &[win_length as u64])
        .map_err(|source| NemoFilterbankError::TensorRead {
            tensor_name: FE_WINDOW,
            source,
        })?;

    Ok(NemoFilterbankPlan {
        n_fft,
        hop_length,
        win_length,
        sample_rate_hz,
        n_mels,
        window,
        mel_filters,
    })
}

fn drop_trailing_frame(stft_frames: usize) -> usize {
    // The centered STFT returns at least one frame on success. NeMo drops
    // the trailing frame before projection and per-feature normalization.
    stft_frames - 1
}

pub(crate) fn frame_count(n_fft: usize, hop: usize, samples: usize) -> Result<usize, StftError> {
    StftFramer::output_frame_count_for(n_fft, hop, PadMode::ZeroCenter, samples)
        .map(drop_trailing_frame)
}

/// Output dimension of three convolutions with kernel 3, stride 2, padding 1.
pub(crate) fn subsampled_dimension(mut dimension: usize) -> Option<usize> {
    for _ in 0..3 {
        dimension = (dimension.checked_add(2)?.checked_sub(3)? / 2) + 1;
    }
    Some(dimension)
}

pub(crate) fn encoder_frame_count(
    n_fft: usize,
    hop: usize,
    expected_rate: u32,
    samples: usize,
    sample_rate_hz: u32,
) -> Result<usize, TopologyError> {
    if sample_rate_hz != expected_rate {
        return Err(TopologyError::UnsupportedSampleRate {
            expected_hz: expected_rate,
            actual_hz: sample_rate_hz,
        });
    }
    let mel_frames =
        frame_count(n_fft, hop, samples).map_err(|error| TopologyError::Unavailable {
            reason: format!("NeMo STFT shape is invalid: {error}"),
        })?;
    if mel_frames == 0 {
        return Err(TopologyError::Unavailable {
            reason: "NeMo audio is too short after the final mel-row drop".to_string(),
        });
    }
    subsampled_dimension(mel_frames).ok_or_else(|| TopologyError::Unavailable {
        reason: "NeMo encoder shape overflowed".to_string(),
    })
}

pub(crate) fn features_from_prepared_audio(
    prepared_audio: &GgmlAsrPreparedAudioView,
    plan: &NemoFilterbankPlan,
) -> Result<NemoMelFeatures, NemoFilterbankError> {
    if prepared_audio.sample_rate_hz != plan.sample_rate_hz
        || prepared_audio.channels != 1
        || prepared_audio.samples_f32.is_empty()
        || prepared_audio
            .samples_f32
            .iter()
            .any(|sample| !sample.is_finite())
    {
        return Err(NemoFilterbankError::InvalidAudioSamples);
    }
    features_from_samples(&prepared_audio.samples_f32, plan)
}

fn features_from_samples(
    samples: &[f32],
    plan: &NemoFilterbankPlan,
) -> Result<NemoMelFeatures, NemoFilterbankError> {
    if samples.is_empty() {
        return Err(NemoFilterbankError::InvalidAudioSamples);
    }

    let emphasized = apply_preemphasis(samples);
    let framer = StftFramer::new(
        plan.n_fft,
        plan.win_length,
        plan.hop_length,
        PadMode::ZeroCenter,
        center_embed_window(&plan.window, plan.n_fft),
    );
    let spectrogram = framer
        .power_spectrogram(&emphasized)
        .map_err(|_| NemoFilterbankError::FrameCountOverflow)?;
    let frame_count = drop_trailing_frame(spectrogram.n_frames);
    if frame_count == 0 {
        return Err(NemoFilterbankError::InvalidAudioSamples);
    }
    let fft_bins = framer.n_fft_bins();
    let power_spectrogram = &spectrogram.data[..frame_count * fft_bins];

    let mut mel_values = mel::project_power(power_spectrogram, fft_bins, &plan.mel_filters);
    log_and_normalize_in_place(&mut mel_values, frame_count, plan.n_mels);
    Ok(NemoMelFeatures {
        n_frames: frame_count,
        n_mels: plan.n_mels,
        data: mel_values,
    })
}

fn apply_preemphasis(samples: &[f32]) -> Vec<f32> {
    let mut emphasized = Vec::with_capacity(samples.len());
    if let Some(first) = samples.first().copied() {
        emphasized.push(first);
    }
    for pair in samples.windows(2) {
        emphasized.push(pair[1] - PREEMPHASIS * pair[0]);
    }
    emphasized
}

fn log_and_normalize_in_place(values: &mut [f32], frame_count: usize, n_mels: usize) {
    for value in values.iter_mut() {
        *value = (*value + LOG_EPSILON).ln();
    }
    for mel_idx in 0..n_mels {
        let mut sum = 0.0f64;
        for frame_idx in 0..frame_count {
            sum += f64::from(values[frame_idx * n_mels + mel_idx]);
        }
        let mean = sum / frame_count as f64;
        let mut var_sum = 0.0f64;
        for frame_idx in 0..frame_count {
            let diff = f64::from(values[frame_idx * n_mels + mel_idx]) - mean;
            var_sum += diff * diff;
        }
        let variance = if frame_count > 1 {
            var_sum / (frame_count - 1) as f64
        } else {
            var_sum
        };
        let mut scale = variance.sqrt();
        if scale.is_nan() {
            scale = 0.0;
        }
        scale += f64::from(NORM_EPSILON);
        for frame_idx in 0..frame_count {
            let index = frame_idx * n_mels + mel_idx;
            values[index] = ((f64::from(values[index]) - mean) / scale) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_plan() -> NemoFilterbankPlan {
        NemoFilterbankPlan {
            n_fft: 8,
            hop_length: 4,
            win_length: 4,
            sample_rate_hz: 16_000,
            n_mels: 2,
            window: vec![1.0, 1.0, 1.0, 1.0],
            mel_filters: vec![
                1.0, 0.0, //
                0.0, 1.0, //
                0.5, 0.5, //
                0.0, 0.0, //
                0.0, 0.0, //
            ],
        }
    }

    #[test]
    fn frontend_rejects_invalid_audio() {
        let plan = test_plan();
        let error = features_from_prepared_audio(
            &GgmlAsrPreparedAudioView {
                sample_rate_hz: 8_000,
                channels: 1,
                samples_f32: vec![0.0, 1.0].into(),
            },
            &plan,
        )
        .expect_err("invalid audio must fail");
        assert!(matches!(error, NemoFilterbankError::InvalidAudioSamples));
    }

    #[test]
    fn frontend_emits_finite_time_major_features() {
        let plan = test_plan();
        let samples = vec![
            0.0, 0.2, 0.6, -0.3, -0.2, 0.4, 0.8, 0.1, -0.5, -0.1, 0.3, 0.7, 0.2, -0.4, -0.2, 0.5,
        ];
        let features = features_from_samples(&samples, &plan).expect("features must build");
        assert_eq!(features.n_mels, 2);
        assert!(features.n_frames >= 2);
        assert_eq!(features.data.len(), features.n_frames * features.n_mels);
        assert!(features.data.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn frontend_applies_per_feature_zero_mean_normalization() {
        let plan = test_plan();
        let samples = vec![
            0.0, 0.3, 0.7, -0.2, -0.1, 0.5, 0.9, 0.2, -0.4, -0.2, 0.2, 0.6, 0.1, -0.3, -0.1, 0.4,
        ];
        let features = features_from_samples(&samples, &plan).expect("features must build");
        for mel_idx in 0..features.n_mels {
            let mean = (0..features.n_frames)
                .map(|frame_idx| features.data[frame_idx * features.n_mels + mel_idx])
                .sum::<f32>()
                / features.n_frames as f32;
            assert!(mean.abs() < 1e-4, "mel {mel_idx} mean={mean}");
        }
    }

    #[test]
    fn frontend_projects_mel_filters_using_mel_major_payload_layout() {
        let plan = test_plan();
        let power = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mel_values = mel::project_power(&power, 5, &plan.mel_filters);
        assert_eq!(mel_values, vec![7.5, 0.5]);
    }

    #[test]
    fn frame_oracle_matches_filterbank_across_hop_and_subsampling_boundaries() {
        let plan = test_plan();
        for (samples, expected_mel, expected_encoder) in
            [(4, 1, 1), (31, 7, 1), (32, 8, 1), (35, 8, 1), (36, 9, 2)]
        {
            let features = features_from_samples(&vec![0.0; samples], &plan).unwrap();
            assert_eq!(features.n_frames, expected_mel);
            assert_eq!(frame_count(8, 4, samples).unwrap(), expected_mel);
            assert_eq!(
                encoder_frame_count(8, 4, 16_000, samples, 16_000).unwrap(),
                expected_encoder
            );
        }
        assert!(features_from_samples(&[0.0; 3], &plan).is_err());
        assert_eq!(frame_count(8, 4, 3).unwrap(), 0);
        assert!(encoder_frame_count(8, 4, 16_000, 3, 16_000).is_err());
        assert!(matches!(
            encoder_frame_count(8, 4, 16_000, 4, 8_000),
            Err(TopologyError::UnsupportedSampleRate { .. })
        ));
        assert!(encoder_frame_count(8, 4, 16_000, usize::MAX, 16_000).is_err());
        assert_eq!(subsampled_dimension(usize::MAX), None);
    }
}
