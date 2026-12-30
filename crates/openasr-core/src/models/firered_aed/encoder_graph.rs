//! AED-specific encoder oracles.

#[cfg(test)]
mod frame_count_tests {
    use super::super::firered_encoder_support::graph::{
        FireRedEncoderError, predicted_encoder_time_frames,
    };

    #[test]
    fn zero_frames_is_empty_input_error() {
        assert!(matches!(
            predicted_encoder_time_frames(0),
            Err(FireRedEncoderError::EmptyInput)
        ));
    }

    #[test]
    fn matches_the_inline_arithmetic_encode_used_before_extraction() {
        // Same conv_out_dim(conv_out_dim(n+6,3,2),3,2) the encoder forward
        // itself runs; regression-pins the extraction in
        // `predicted_encoder_time_frames` against silent drift.
        for n_frames in [1usize, 10, 273, 1000, 20_000] {
            let padded = n_frames + 6;
            let conv1 = (padded - 3) / 2 + 1;
            let expected = (conv1 - 3) / 2 + 1;
            assert_eq!(
                predicted_encoder_time_frames(n_frames).unwrap(),
                expected,
                "mismatch for n_frames={n_frames}"
            );
        }
    }

    /// A 210s window (16 kHz mono, 10ms fbank hop) predicts an encoder frame
    /// count comfortably past the `pe_len=9999` -> 5000-frame capacity
    /// (~200s) declared in `runtime_contract`'s parsed-metadata test --
    /// this is the exact shape `FireRedAedGgmlExecutor::execute_inner`'s
    /// PE-capacity preflight check (issue #158) must catch before ever
    /// building the encoder graph.
    #[test]
    fn oversized_window_predicts_past_pe_capacity() {
        let raw_fbank_frames = 210 * 100; // 10ms hop => 100 frames/sec
        let predicted = predicted_encoder_time_frames(raw_fbank_frames).unwrap();
        assert!(
            predicted > 5000,
            "expected a 210s window to predict past the 5000-frame PE capacity, got {predicted}"
        );
    }
}
