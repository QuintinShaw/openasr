use crate::NativeAsrError;
pub(super) use crate::models::audio_frontend::whisper_log_mel::{
    WHISPER_HOP_LENGTH, WHISPER_SAMPLE_RATE_HZ,
};
use crate::models::audio_frontend::whisper_log_mel::{
    WhisperMelFeatures, whisper_mel_features_from_samples,
};
use crate::models::ggml_asr_executor::GgmlAsrPreparedAudioView;

pub(super) const WHISPER_CHANNELS: u16 = 1;

pub(super) fn whisper_mel_features_from_prepared_audio_v0(
    prepared_audio: &GgmlAsrPreparedAudioView,
    n_mels: usize,
    target_frames: usize,
) -> Result<WhisperMelFeatures, NativeAsrError> {
    if prepared_audio.sample_rate_hz != WHISPER_SAMPLE_RATE_HZ {
        return Err(NativeAsrError::SessionFailed {
            message: format!(
                "Whisper frontend requires sample_rate_hz={}, got {}",
                WHISPER_SAMPLE_RATE_HZ, prepared_audio.sample_rate_hz
            ),
        });
    }
    if prepared_audio.channels != WHISPER_CHANNELS {
        return Err(NativeAsrError::SessionFailed {
            message: format!(
                "Whisper frontend requires channels={}, got {}",
                WHISPER_CHANNELS, prepared_audio.channels
            ),
        });
    }

    whisper_mel_features_from_samples(&prepared_audio.samples_f32, n_mels, target_frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_features_are_finite_with_expected_shape() {
        let audio = GgmlAsrPreparedAudioView::mono_16khz(vec![0.0_f32; 16_000]);
        let mel = whisper_mel_features_from_prepared_audio_v0(&audio, 80, 32).unwrap();
        assert_eq!(mel.n_mels, 80);
        assert_eq!(mel.n_frames, 32);
        assert_eq!(mel.data.len(), 80 * 32);
        assert!(mel.data.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn impulse_features_are_finite_with_expected_shape() {
        let mut samples = vec![0.0_f32; 16_000];
        samples[0] = 1.0;
        let audio = GgmlAsrPreparedAudioView::mono_16khz(samples);
        let mel = whisper_mel_features_from_prepared_audio_v0(&audio, 80, 64).unwrap();
        assert_eq!(mel.n_mels, 80);
        assert_eq!(mel.n_frames, 64);
        assert_eq!(mel.data.len(), 80 * 64);
        assert!(mel.data.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn reject_invalid_sample_rate_fail_closed() {
        let audio = GgmlAsrPreparedAudioView {
            sample_rate_hz: 8_000,
            channels: 1,
            samples_f32: vec![0.0, 0.1, 0.2].into(),
        };
        let error = whisper_mel_features_from_prepared_audio_v0(&audio, 80, 16)
            .unwrap_err()
            .to_string();
        assert!(error.contains("sample_rate_hz=16000"), "{error}");
    }

    #[test]
    fn reject_non_finite_input_fail_closed() {
        let audio = GgmlAsrPreparedAudioView::mono_16khz(vec![0.0, f32::NAN, 0.2]);
        let error = whisper_mel_features_from_prepared_audio_v0(&audio, 80, 16)
            .unwrap_err()
            .to_string();
        assert!(error.contains("non-finite"), "{error}");
    }
}
