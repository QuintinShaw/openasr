//! Host input preparation for SAN-M, with or without a prompt.

#[derive(Debug, thiserror::Error)]
// Keep the original diagnostic for callers forwarding the error as text.
#[error("sensevoice encoder shape error: {reason}")]
pub(crate) struct SanmInputError {
    reason: String,
}

/// Encoder input: the host-prepared `[feature_dim, n_frames]` matrix
/// (feature-fastest): optional prompt embeddings followed by LFR features,
/// scaled by `sqrt(d_model)` with sinusoidal positions added.
#[derive(Debug, Clone)]
pub(crate) struct SanmEncoderInput {
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub feature_dim: usize,
}

/// Build the encoder input matrix from optional prompt-embedding rows and the
/// LFR+CMVN features: `x = concat(prompt, lfr) * sqrt(d_model) + sinusoidal_pe`
/// (FunASR `SinusoidalPositionEncoder`: positions start at 1, first half sin,
/// second half cos, inverse timescales `exp(-i * ln(10000) / (depth/2 - 1))`).
pub(crate) fn build_sanm_encoder_input(
    prompt_rows: &[&[f32]],
    lfr_features: &[f32],
    feature_dim: usize,
    d_model: usize,
) -> Result<SanmEncoderInput, SanmInputError> {
    if feature_dim == 0 || !lfr_features.len().is_multiple_of(feature_dim) {
        return Err(SanmInputError {
            reason: format!(
                "lfr feature length {} is not a multiple of feature dim {feature_dim}",
                lfr_features.len()
            ),
        });
    }
    for row in prompt_rows {
        if row.len() != feature_dim {
            return Err(SanmInputError {
                reason: format!(
                    "prompt row has {} values, expected feature dim {feature_dim}",
                    row.len()
                ),
            });
        }
    }
    let half = feature_dim / 2;
    if half < 2 {
        return Err(SanmInputError {
            reason: format!("feature dim {feature_dim} too small for sinusoidal PE"),
        });
    }
    let lfr_frames = lfr_features.len() / feature_dim;
    let shape_overflow = || SanmInputError {
        reason: "encoder input shape overflowed".to_string(),
    };
    let n_frames = prompt_rows
        .len()
        .checked_add(lfr_frames)
        .ok_or_else(shape_overflow)?;
    let len = n_frames
        .checked_mul(feature_dim)
        .ok_or_else(shape_overflow)?;
    let scale = (d_model as f32).sqrt();

    let mut data = Vec::with_capacity(len);
    for row in prompt_rows {
        data.extend_from_slice(row);
    }
    data.extend_from_slice(lfr_features);
    for value in &mut data {
        *value *= scale;
    }

    // Sinusoidal PE over the concatenated sequence.
    let inv_timescales: Vec<f64> = sanm_inverse_timescales(half).collect();
    for frame in 0..n_frames {
        let position = (frame + 1) as f64;
        let row = &mut data[frame * feature_dim..(frame + 1) * feature_dim];
        for (i, &inv) in inv_timescales.iter().enumerate() {
            let scaled = position * inv;
            row[i] += scaled.sin() as f32;
            row[half + i] += scaled.cos() as f32;
        }
    }

    Ok(SanmEncoderInput {
        data,
        n_frames,
        feature_dim,
    })
}

/// Compute in f64 for the host path; the device graph uploads these as f32.
/// Callers validate that `half >= 2`.
pub(crate) fn sanm_inverse_timescales(half: usize) -> impl Iterator<Item = f64> {
    let log_timescale_increment = (10_000.0f64).ln() / (half as f64 - 1.0);
    (0..half).map(move |i| (-(i as f64) * log_timescale_increment).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_prompt_shifts_lfr_positions_without_changing_channel_layout() {
        let prompt = [1.0, 2.0, 3.0, 4.0];
        let lfr = [1.0, 2.0, 3.0, 4.0];
        let with_prompt = build_sanm_encoder_input(&[&prompt], &lfr, 4, 4).unwrap();
        let no_prompt = build_sanm_encoder_input(&[], &lfr, 4, 4).unwrap();
        assert_eq!((with_prompt.n_frames, with_prompt.feature_dim), (2, 4));
        assert_eq!((no_prompt.n_frames, no_prompt.feature_dim), (1, 4));
        assert_eq!(&with_prompt.data[..4], no_prompt.data.as_slice());
        let expected_row = |position: f32| {
            let slow = position * 0.0001;
            [
                2.0 + position.sin(),
                4.0 + slow.sin(),
                6.0 + position.cos(),
                8.0 + slow.cos(),
            ]
        };
        for (row, expected) in with_prompt
            .data
            .chunks_exact(4)
            .zip([expected_row(1.0), expected_row(2.0)])
        {
            for (&actual, expected) in row.iter().zip(expected) {
                assert!((actual - expected).abs() <= 1e-6);
            }
        }
    }

    #[test]
    fn rejects_mismatched_prompt_and_lfr_widths() {
        assert!(build_sanm_encoder_input(&[&[0.0; 3]], &[0.0; 4], 4, 4).is_err());
        assert!(build_sanm_encoder_input(&[], &[0.0; 3], 4, 4).is_err());
    }
}
