//! Fixed 16 kHz FunASR `WavFrontend` fbank and low-frame-rate stacking.

use crate::models::kaldi_fbank::{
    KaldiFbankConfig, KaldiFbankError, KaldiFbankFrontend, KaldiWindowKind,
};

/// 16 kHz, 25 ms window / 10 ms shift, 80 mel bins (FunASR `WavFrontend` fbank).
pub(crate) const SAMPLE_RATE_HZ: u32 = 16_000;
pub(crate) const NUM_MEL_BINS: usize = 80;

const FRONTEND_CONFIG: KaldiFbankConfig = KaldiFbankConfig {
    sample_rate_hz: SAMPLE_RATE_HZ,
    frame_length: 400, // 25 ms @ 16 kHz
    frame_shift: 160,  // 10 ms @ 16 kHz
    fft_size: 512,     // next pow2 >= 400 (kaldi rounds the window up)
    num_mel_bins: NUM_MEL_BINS,
    mel_low_hz: 20.0,
    mel_high_hz: 8_000.0, // high_freq <= 0 in kaldi => Nyquist (8 kHz)
    preemph_coeff: 0.97,
    input_scale: 32_768.0, // float [-1, 1] -> int16 magnitude
    log_energy_floor: 1.192_092_9e-7,
    // Kaldi Hamming window (the checkpoint's `frontend_conf.window: hamming`).
    window: KaldiWindowKind::Hamming,
};

/// LFR (low frame rate) stacking for these FunASR checkpoints: stack `m = 7`
/// consecutive fbank frames per output frame, advancing by `n = 6` frames.
pub(crate) const LFR_M: usize = 7;
pub(crate) const LFR_N: usize = 6;
/// SenseVoice CMVN operates on the LFR-stacked feature: `80 * 7 = 560` dims.
#[cfg(test)]
pub(crate) const LFR_FEATURE_DIM: usize = NUM_MEL_BINS * LFR_M;

/// Count the exact snip-edges fbank rows produced by this frontend's live
/// configuration without allocating feature storage.
pub(crate) fn sanm_fbank_frame_count(samples: usize) -> usize {
    FRONTEND_CONFIG.frame_count(samples)
}

/// Count FunASR LFR rows from an already-counted fbank time axis.
pub(crate) fn sanm_lfr_frame_count(fbank_frames: usize) -> usize {
    fbank_frames.div_ceil(LFR_N)
}

/// Exact count-only oracle for the full fbank -> LFR frontend time axis.
pub(crate) fn sanm_lfr_frame_count_for_samples(samples: usize) -> usize {
    sanm_lfr_frame_count(sanm_fbank_frame_count(samples))
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum SanmFrontendError {
    #[error("sensevoice frontend requires finite 16 kHz mono f32 audio")]
    UnsupportedAudio,
    #[error("sensevoice frontend produced no fbank frames from {samples} samples")]
    NoFrames { samples: usize },
    #[error(
        "sensevoice cmvn vector '{name}' has {actual} values, expected {expected} (LFR feature dim)"
    )]
    CmvnLen {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("sensevoice LFR features {frames}x{stride} do not match feature dim {expected}")]
    FeatureShape {
        frames: usize,
        stride: usize,
        expected: usize,
    },
}

impl From<KaldiFbankError> for SanmFrontendError {
    fn from(error: KaldiFbankError) -> Self {
        match error {
            KaldiFbankError::UnsupportedAudio => Self::UnsupportedAudio,
            KaldiFbankError::NoFrames { samples } => Self::NoFrames { samples },
        }
    }
}

/// Pre-CMVN 80-mel fbank features, row-major `[frame][mel]` (mel innermost).
pub(crate) type SanmFbankFeatures = crate::models::kaldi_fbank::KaldiFbankFeatures;

/// LFR-stacked features, row-major `[lfr_frame][560]` (stacked mel innermost).
/// This is the layout the SAN-M encoder consumes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SanmLfrFeatures {
    pub data: Vec<f32>,
    #[cfg(test)]
    pub n_frames: usize,
    pub feature_dim: usize,
}

pub(crate) struct SanmFbankFrontend {
    inner: KaldiFbankFrontend,
}

impl std::fmt::Debug for SanmFbankFrontend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SenseVoiceFbankFrontend")
            .finish_non_exhaustive()
    }
}

impl Default for SanmFbankFrontend {
    fn default() -> Self {
        Self::new()
    }
}

impl SanmFbankFrontend {
    pub(crate) fn new() -> Self {
        Self {
            inner: KaldiFbankFrontend::new(FRONTEND_CONFIG),
        }
    }

    /// Compute pre-CMVN kaldi log-mel features for 16 kHz mono `samples`
    /// (float in `[-1, 1]`). `snip_edges=true`: frame count is
    /// `1 + (len - FRAME_LENGTH) / FRAME_SHIFT`.
    pub(crate) fn compute(&self, samples: &[f32]) -> Result<SanmFbankFeatures, SanmFrontendError> {
        Ok(self.inner.compute(samples)?)
    }
}

/// Apply FunASR LFR (low frame rate) stacking to `[n_frames, feature_dim]`
/// row-major features, producing `[ceil(n_frames / LFR_N), feature_dim * LFR_M]`.
///
/// Matches FunASR's `apply_lfr(inputs, lfr_m, lfr_n)`:
/// - the output frame count is `ceil(n_frames / LFR_N)` computed from the
///   *original* (pre-padding) frame count,
/// - left-pad `(LFR_M - 1) / 2` copies of the *first* frame,
/// - output `i` concatenates frames `[i*LFR_N, i*LFR_N + LFR_M)` of the padded
///   input; if it runs past the padded end, it repeats the *last* input frame
///   until it holds `LFR_M` frames.
pub(crate) fn apply_lfr(
    features: &[f32],
    feature_dim: usize,
) -> Result<SanmLfrFeatures, SanmFrontendError> {
    if feature_dim == 0 || !features.len().is_multiple_of(feature_dim) {
        return Err(SanmFrontendError::FeatureShape {
            frames: features.len() / feature_dim.max(1),
            stride: feature_dim,
            expected: feature_dim,
        });
    }
    let n_frames = features.len() / feature_dim;
    if n_frames == 0 {
        return Err(SanmFrontendError::NoFrames { samples: 0 });
    }
    let frame = |idx: usize| -> &[f32] {
        let clamped = idx.min(n_frames - 1);
        &features[clamped * feature_dim..(clamped + 1) * feature_dim]
    };
    let left_pad = (LFR_M - 1) / 2;

    // FunASR sizes the output from the ORIGINAL frame count (before the left
    // padding is prepended), not the padded length.
    let out_frames = sanm_lfr_frame_count(n_frames);
    let out_dim = feature_dim * LFR_M;
    let mut out = vec![0.0f32; out_frames * out_dim];
    for i in 0..out_frames {
        let base = i * LFR_N;
        for m in 0..LFR_M {
            // Before the first frame and after the last, repeat the edge.
            let src = frame((base + m).saturating_sub(left_pad));
            let dst = &mut out[i * out_dim + m * feature_dim..i * out_dim + (m + 1) * feature_dim];
            dst.copy_from_slice(src);
        }
    }
    Ok(SanmLfrFeatures {
        data: out,
        #[cfg(test)]
        n_frames: out_frames,
        feature_dim: out_dim,
    })
}
