//! SenseVoice CMVN and frontend oracles.

use super::sanm_support::frontend::SanmFrontendError;
pub(crate) use super::sanm_support::frontend::{
    SAMPLE_RATE_HZ, SanmFbankFrontend as SenseVoiceFbankFrontend, apply_lfr,
    sanm_lfr_frame_count_for_samples as sensevoice_lfr_frame_count_for_samples,
};

/// Apply the pack's `am.mvn` CMVN `(x + neg_mean) * inv_stddev` in place, per LFR
/// feature dim. `features` is row-major `[frames, feature_dim]`; `neg_mean` and
/// `inv_stddev` are the baked CMVN vectors (both length `feature_dim`, i.e. 560).
pub(crate) fn apply_cmvn(
    features: &mut [f32],
    feature_dim: usize,
    neg_mean: &[f32],
    inv_stddev: &[f32],
) -> Result<(), SanmFrontendError> {
    if neg_mean.len() != feature_dim {
        return Err(SanmFrontendError::CmvnLen {
            name: "am.mvn.neg_mean",
            expected: feature_dim,
            actual: neg_mean.len(),
        });
    }
    if inv_stddev.len() != feature_dim {
        return Err(SanmFrontendError::CmvnLen {
            name: "am.mvn.inv_stddev",
            expected: feature_dim,
            actual: inv_stddev.len(),
        });
    }
    if feature_dim == 0 || !features.len().is_multiple_of(feature_dim) {
        return Err(SanmFrontendError::FeatureShape {
            frames: features.len() / feature_dim.max(1),
            stride: feature_dim,
            expected: feature_dim,
        });
    }
    for frame in features.chunks_exact_mut(feature_dim) {
        for ((value, add), scale) in frame.iter_mut().zip(neg_mean).zip(inv_stddev) {
            *value = (*value + *add) * *scale;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::sanm_support::frontend::*;
    use super::apply_cmvn;

    #[test]
    fn produces_80_bin_snip_edges_fbank() {
        // 2380 ms -> 236 frames (1 + (38080 - 400) / 160).
        let samples = vec![0.01f32; 38_080];
        let features = SanmFbankFrontend::new().compute(&samples).expect("fbank");
        assert_eq!(features.n_mels, 80);
        assert_eq!(features.n_frames, 236);
        assert_eq!(sanm_fbank_frame_count(samples.len()), 236);
        assert_eq!(sanm_lfr_frame_count_for_samples(samples.len()), 40);
        assert_eq!(features.data.len(), 236 * 80);
        assert!(features.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_too_short_audio() {
        let samples = vec![0.0f32; 200];
        assert!(matches!(
            SanmFbankFrontend::new().compute(&samples),
            Err(SanmFrontendError::NoFrames { samples: 200 })
        ));
        assert_eq!(sanm_fbank_frame_count(samples.len()), 0);
        assert_eq!(sanm_lfr_frame_count_for_samples(samples.len()), 0);
    }

    #[test]
    fn count_oracles_pin_fbank_and_lfr_boundaries() {
        let frame_length = 400;
        let frame_shift = 160;
        assert_eq!(sanm_fbank_frame_count(frame_length - 1), 0);
        assert_eq!(sanm_fbank_frame_count(frame_length), 1);
        assert_eq!(sanm_fbank_frame_count(frame_length + frame_shift - 1), 1);
        assert_eq!(sanm_fbank_frame_count(frame_length + frame_shift), 2);
        assert_eq!(sanm_lfr_frame_count(0), 0);
        assert_eq!(sanm_lfr_frame_count(LFR_N), 1);
        assert_eq!(sanm_lfr_frame_count(LFR_N + 1), 2);
    }

    /// Hand-computed LFR check with a tiny feature_dim (2) so the stacking and
    /// padding geometry is pinned exactly. FunASR `apply_lfr` with m=7, n=6:
    /// left_pad = (7-1)/2 = 3 copies of frame 0; padded_len = n + 3.
    #[test]
    fn lfr_stacks_seven_frames_stride_six_with_edge_padding() {
        // 5 frames, feature_dim 2: frame k = [k, k+100].
        let feature_dim = 2usize;
        let n_frames = 5usize;
        let mut feats = Vec::new();
        for k in 0..n_frames {
            feats.push(k as f32);
            feats.push(k as f32 + 100.0);
        }
        let lfr = apply_lfr(&feats, feature_dim).expect("lfr");
        assert_eq!(lfr.feature_dim, feature_dim * LFR_M); // 14
        // out_frames = ceil(ORIGINAL 5 / 6) = 1 (FunASR sizes from the
        // pre-padding count, NOT the padded length 8).
        assert_eq!(lfr.n_frames, 1);

        // Padded frame sequence (by original index, clamped):
        //   [0, 0, 0, 0, 1, 2, 3, 4]  (3 left-pad copies of frame 0)
        // Output 0: padded[0..7] = frames [0,0,0,0,1,2,3].
        let out0 = &lfr.data[0..lfr.feature_dim];
        let expect0: Vec<f32> = [0, 0, 0, 0, 1, 2, 3]
            .iter()
            .flat_map(|&k| [k as f32, k as f32 + 100.0])
            .collect();
        assert_eq!(out0, expect0.as_slice());
    }

    /// A 13-frame input exercises the tail-padding path: out = ceil(13/6) = 3,
    /// and output 2 (base 12) runs past the padded end (16), repeating frame 12.
    #[test]
    fn lfr_tail_frame_repeats_last_input_frame() {
        let feature_dim = 1usize;
        let feats: Vec<f32> = (0..13).map(|k| k as f32).collect();
        let lfr = apply_lfr(&feats, feature_dim).expect("lfr");
        assert_eq!(lfr.n_frames, 3);
        // padded = [0,0,0, 0..12] (16 entries).
        assert_eq!(&lfr.data[0..7], &[0., 0., 0., 0., 1., 2., 3.]);
        assert_eq!(&lfr.data[7..14], &[3., 4., 5., 6., 7., 8., 9.]);
        // base 12: padded[12..16] = frames 9,10,11,12 then repeat frame 12.
        assert_eq!(&lfr.data[14..21], &[9., 10., 11., 12., 12., 12., 12.]);
    }

    #[test]
    fn lfr_output_dim_is_560_for_80_mel() {
        // 60 fbank frames of 80-mel -> stacked 560-dim; out frames = ceil(60/6).
        let feats = vec![0.5f32; 60 * NUM_MEL_BINS];
        let lfr = apply_lfr(&feats, NUM_MEL_BINS).expect("lfr");
        assert_eq!(lfr.feature_dim, LFR_FEATURE_DIM);
        assert_eq!(lfr.feature_dim, 560);
        assert_eq!(lfr.n_frames, 60usize.div_ceil(LFR_N));
        assert_eq!(lfr.data.len(), lfr.n_frames * 560);
    }

    #[test]
    fn cmvn_applies_per_dim_affine() {
        // (x + neg_mean) * inv_stddev, per dim.
        let mut feats = vec![1.0, 2.0, 3.0, 4.0];
        apply_cmvn(&mut feats, 2, &[-0.5, -1.0], &[2.0, 0.5]).expect("cmvn");
        // row0: ((1-0.5)*2, (2-1)*0.5) = (1.0, 0.5); row1: ((3-0.5)*2, (4-1)*0.5).
        assert_eq!(feats, vec![1.0, 0.5, 5.0, 1.5]);
    }

    #[test]
    fn cmvn_rejects_mismatched_vector() {
        let mut feats = vec![0.0; 4];
        assert!(apply_cmvn(&mut feats, 2, &[0.0], &[1.0, 1.0]).is_err());
    }

    /// Offline parity harness against reference FunASR/torchaudio features.
    /// Ignored by default (requires locally generated reference files); run as:
    ///
    /// ```text
    /// SENSEVOICE_PARITY_DIR=/path/to/refs \
    ///   cargo test -p openasr-core sensevoice_frontend_parity -- --ignored --nocapture
    /// ```
    ///
    /// The directory must hold `jfk_samples_f32.bin` (16 kHz mono f32 PCM),
    /// `jfk_fbank_ref.bin` ([T, 80] f32), `jfk_lfr_cmvn_ref.bin` ([T', 560] f32),
    /// `cmvn_neg_mean.bin` + `cmvn_istd.bin` (560 f32 each), all little-endian,
    /// produced by `torchaudio.compliance.kaldi.fbank(window_type="hamming",
    /// dither=0)` + FunASR `apply_lfr(7, 6)` + the checkpoint's `am.mvn`.
    #[test]
    #[ignore = "requires SENSEVOICE_PARITY_DIR with locally generated reference features"]
    fn sensevoice_frontend_parity_vs_reference() {
        let dir = std::path::PathBuf::from(
            std::env::var("SENSEVOICE_PARITY_DIR").expect("SENSEVOICE_PARITY_DIR must be set"),
        );
        let read_f32 = |name: &str| -> Vec<f32> {
            let bytes =
                std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let samples = read_f32("jfk_samples_f32.bin");
        let fbank_ref = read_f32("jfk_fbank_ref.bin");
        let lfr_cmvn_ref = read_f32("jfk_lfr_cmvn_ref.bin");
        let neg_mean = read_f32("cmvn_neg_mean.bin");
        let istd = read_f32("cmvn_istd.bin");

        let fbank = SanmFbankFrontend::new().compute(&samples).expect("fbank");
        assert_eq!(
            fbank.data.len(),
            fbank_ref.len(),
            "fbank frame count mismatch: rust {} vs ref {}",
            fbank.n_frames,
            fbank_ref.len() / NUM_MEL_BINS
        );
        let fbank_err = fbank
            .data
            .iter()
            .zip(&fbank_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let mut lfr = apply_lfr(&fbank.data, fbank.n_mels).expect("lfr");
        apply_cmvn(&mut lfr.data, lfr.feature_dim, &neg_mean, &istd).expect("cmvn");
        assert_eq!(
            lfr.data.len(),
            lfr_cmvn_ref.len(),
            "lfr+cmvn shape mismatch"
        );
        let lfr_err = lfr
            .data
            .iter()
            .zip(&lfr_cmvn_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        println!("sensevoice frontend parity: fbank max-abs-err = {fbank_err:e}");
        println!("sensevoice frontend parity: lfr+cmvn max-abs-err = {lfr_err:e}");
        assert!(fbank_err < 2e-3, "fbank parity too loose: {fbank_err}");
        assert!(lfr_err < 1e-3, "lfr+cmvn parity too loose: {lfr_err}");
    }

    #[test]
    fn full_pipeline_frontend_to_lfr_to_cmvn_is_finite() {
        let samples = vec![0.02f32; 32_000]; // 2 s
        let fbank = SanmFbankFrontend::new().compute(&samples).expect("fbank");
        let mut lfr = apply_lfr(&fbank.data, fbank.n_mels).expect("lfr");
        assert_eq!(lfr.feature_dim, LFR_FEATURE_DIM);
        let neg_mean = vec![0.0f32; LFR_FEATURE_DIM];
        let inv_stddev = vec![1.0f32; LFR_FEATURE_DIM];
        apply_cmvn(&mut lfr.data, lfr.feature_dim, &neg_mean, &inv_stddev).expect("cmvn");
        assert!(lfr.data.iter().all(|v| v.is_finite()));
    }
}
