//! Compatibility exports for FireRed LLM, plus AED-specific encoder oracles.

pub(crate) use super::firered_encoder_support::graph::{
    FireRedEncoderGraphRuntime, predicted_encoder_time_frames, start_firered_component_receipt,
};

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

#[cfg(test)]
mod parity_tests {
    //! Dev-only numeric parity check against the real FireRedASR2-AED
    //! checkpoint + reference PyTorch inference. Not part of the default
    //! suite: the fp16 `.oasr` pack (~2.2 GB, derived from a private
    //! downloaded checkpoint) and cached wav are dev-machine artifacts, never
    //! committed. `#[ignore]`d and silently skipped if the pack is absent so
    //! `cargo nextest run --workspace` stays green on a clean checkout.
    //!
    //! ## Pin history (read this before touching the constants below)
    //!
    //! This pin was originally captured 2026-07 (#32) against **v1**
    //! (`FireRedTeam/FireRedASR-AED-L`) in the same commit that swapped the
    //! shipped importer/runtime over to **v2** (`FireRedTeam/FireRedASR2-AED`,
    //! 8667-token vocab) -- the reference was never regenerated for the
    //! checkpoint the test actually exercises, so it silently pinned the
    //! wrong model's numbers from day one. Re-pinned 2026-07-23 against the
    //! real v2 checkpoint (see below); if you ever port to a v3 checkpoint,
    //! **regenerate this pin against v3**, do not carry it forward.
    //!
    //! ## v2 reference generation (2026-07-23)
    //!
    //! - Checkpoint: `FireRedTeam/FireRedASR2-AED` `model.pth.tar`
    //!   (sha256 `4677cbd30988d63ed3e777f6a42a1e5260a3865317f6e15e488bef40954f7054`,
    //!   matches the HF-hosted LFS blob).
    //! - Official code: `FireRedTeam/FireRedASR2S` pinned commit
    //!   `4e7d9aaf4482a47cec1724807026b9b151926eb5`.
    //! - Generator: `tooling/firered2-reference-dumper/dump_aed_encoder.py`
    //!   (see that tool's README for the full command).
    //! - `enc_outputs.shape == [1, 275, 1280]`, `lengths == [275]`.
    //! - Full frame-0 (all 1280 dims, not just the first 8) is committed as a
    //!   5 KB fixture, `testdata/firered_aed_v2_encoder_frame0_reference.f32`
    //!   (row-major f32, little-endian) -- see "assertion design" below for
    //!   why the pin now covers the whole vector instead of 8 values.
    //!
    //! ## Evidence chain for the tolerance (do not re-tighten without re-reading this)
    //!
    //! 1. **fp16-weight-storage discriminator**: round-tripping every loaded
    //!    encoder weight through `w.half().float()` before running the pure
    //!    PyTorch reference (`dump_aed_encoder.py --fp16-weights`) perturbs
    //!    frame0 by at most **8.5e-4** -- three orders of magnitude below the
    //!    residual against our `.oasr` pack. Weight storage precision is NOT
    //!    the source of the gap.
    //! 2. **Relative positional encoding**: `build_relative_positional_encoding`
    //!    vs the official `RelPositionalEncoding.forward` for T=275/d_model=1280
    //!    match to max diff **3.0e-5** (702,720 values compared) -- pure fp32
    //!    noise, ruled out as a suspect.
    //! 3. **Per-block bisection** (subsample stem + all 16 Conformer blocks,
    //!    valid frames only, mean `|diff|` over the whole `[273, 1280]` tensor):
    //!    subsample 0.0006 -> block00 0.0057 -> block01 0.0122 -> block02
    //!    0.0300 -> ... -> block13 0.1081 -> **block14 0.1374** -> block15
    //!    (final output) **0.0208**. Growth is roughly a steady ~1.1-1.3x per
    //!    block (consistent with compounding fp32 rounding through repeated
    //!    LayerNorm/softmax nonlinearities), until the *final block's own
    //!    output LayerNorm* compresses the accumulated error back down --
    //!    every block ends in its own affine LayerNorm, and LayerNorm
    //!    (dividing by per-frame variance) is exactly the operation that
    //!    claws back a scale-like perturbation.
    //! 4. **Intra-block14 tap breakdown** (ffn1_out -> attn_out -> conv_out ->
    //!    ffn2_out -> block_out, the four sub-steps plus the block's own
    //!    final norm) found the block14 `max` spike (31.8, vs ~4 in
    //!    neighboring blocks) traces to `ffn2_out` (post FF2 residual, PRE the
    //!    block's own final LayerNorm): max diff **297.7** at one specific
    //!    (frame, channel) position, immediately compressed to 31.8 by that
    //!    same block's `out_norm`. Inspecting the raw activations there found
    //!    the textbook "massive activations" phenomenon (a small number of
    //!    channels a trained transformer/conformer uses as an implicit
    //!    bias/attention-sink, reaching values 100-1000x the typical
    //!    magnitude): **17 of 1280 channels** in `ffn2_out` reach absolute
    //!    values of 500-3439 (median |activation| across the tensor is only
    //!    2.2) -- e.g. channel 237 is rust=2756.16 vs the PyTorch reference's
    //!    3053.89, channel 1141 is rust=-59.83 vs -66.38. Both implementations
    //!    land on the *same order of magnitude and sign* at these channels;
    //!    they are not missing or wrong, they are numerically delicate: any
    //!    ~1% relative discrepancy from ggml's vs PyTorch's non-bit-identical
    //!    fp32 reduction order (`mul_mat`/`softmax`/`LayerNorm` do not sum in
    //!    the same order across two independently-implemented kernels) turns
    //!    into a double- or triple-digit *absolute* diff exactly at these
    //!    channels, while the other ~1260 channels stay at 1e-2-1e-1.
    //! 5. **Cross-thread-count self-noise baseline**: re-ran the pure PyTorch
    //!    reference twice on the same machine with `OMP_NUM_THREADS`/
    //!    `MKL_NUM_THREADS` set to 1 vs 8. Every block's full output,
    //!    including the hot channels, was **bit-identical** (max diff
    //!    0.0 across all 16 blocks) between the two runs. This CPU/PyTorch
    //!    build has zero self-noise from thread-count at this shape -- so the
    //!    residual we see is not generic "any two fp32 runs jitter a bit", it
    //!    specifically requires crossing implementations (ggml's kernels vs
    //!    PyTorch's), consistent with (4)'s reduction-order explanation and
    //!    ruling out thread-count nondeterminism as a contributor.
    //!
    //! **Conclusion**: the residual is real, reproducible, and fully
    //! explained by non-bit-identical fp32 reductions landing on a handful of
    //! massive-activation channels this checkpoint happens to have -- not a
    //! missing operation, wrong shape, sign error, or precision bug on either
    //! side. There is nothing to "fix": forcing bit-identical reduction order
    //! against an arbitrary PyTorch build is not a goal this runtime has ever
    //! had elsewhere (whisper/qwen/cohere/etc. all carry similar fp32-vs-fp32
    //! tolerances). **Do not "fix" a future failure here by chasing exact
    //! reduction-order parity with PyTorch**. A structural regression should
    //! normally spread error across more than the handful of hot channels.
    //!
    //! ## Assertion design
    //!
    //! Two independent bounds over the **full 1280-dim frame0 vector** (not
    //! just 8 values -- the per-block bisection above found meaningfully
    //! larger diffs outside the first 8 dims):
    //! - `max_abs_diff < 0.4`: covers the measured 0.332 with ~20% headroom.
    //!   This bound alone is a weak regression detector, because it's exactly
    //!   the metric the massive-activation channels dominate (see (4) above)
    //!   -- a single hot channel jittering a bit more on some future
    //!   checkpoint/build can move this number without anything being wrong.
    //! - `mean_abs_diff < 0.15`: the sensitive bound. Frame0's measured mean
    //!   is 0.076 (roughly 2x the whole-tensor average of 0.021 -- frame0
    //!   happens to be a somewhat-worse-than-typical frame, not the best
    //!   case). A hot-channel-only noise source cannot move this metric much
    //!   (it's one channel out of 1280, diluted 1280x by the mean), so a real
    //!   regression -- a wrong operation, wrong sign, wrong shape, a missing
    //!   mask -- would spread error across most/all channels and move `mean`
    //!   by roughly an order of magnitude, not the ~2x headroom this bound
    //!   allows for.
    use super::super::firered_encoder_support::graph::FireRedEncoderGraphRuntime;
    use crate::ggml_runtime::{
        build_runtime_tensor_reader_from_preflight, load_runtime_source_metadata_and_tensor_index,
    };
    use std::path::Path;

    use super::super::firered_encoder_support::frontend::{FireRedFbankFrontend, apply_cmvn};
    use super::super::runtime_contract::parse_firered_aed_execution_metadata;

    fn dev_pack_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/firered-out/firered-aed-l-fp16.oasr")
    }

    fn dev_wav_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav")
    }

    #[test]
    #[ignore = "requires the private dev-only firered-aed-l-fp16.oasr pack; see module docs"]
    fn encoder_matches_reference_pytorch_output_on_jfk_wav() {
        let pack_path = dev_pack_path();
        if !pack_path.exists() {
            eprintln!("skipping: {} not present", pack_path.display());
            return;
        }

        let preflight =
            load_runtime_source_metadata_and_tensor_index(&pack_path).expect("read gguf preflight");
        let metadata_view = preflight.metadata.as_ref();
        let metadata =
            parse_firered_aed_execution_metadata(metadata_view).expect("parse firered metadata");

        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            dev_wav_path(),
            "firered encoder parity test",
            "firered encoder parity test",
        )
        .expect("load jfk.wav");

        let frontend = FireRedFbankFrontend::new();
        let mut fbank = frontend.compute(&samples).expect("compute fbank");

        let reader =
            build_runtime_tensor_reader_from_preflight(&preflight).expect("open tensor reader");
        let feature_dim = [metadata.feature_dim as u64];
        let neg_mean = reader
            .host_tensor_f32_copy_by_name("frontend.cmvn.neg_mean", &feature_dim)
            .expect("read neg_mean");
        let inv_stddev = reader
            .host_tensor_f32_copy_by_name("frontend.cmvn.inv_stddev", &feature_dim)
            .expect("read inv_stddev");
        apply_cmvn(&mut fbank.data, fbank.n_mels, &neg_mean, &inv_stddev).expect("apply cmvn");

        let mut runtime = FireRedEncoderGraphRuntime::new(
            &preflight,
            metadata,
            crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        )
        .expect("build encoder runtime");
        let output = runtime.encode(&fbank.data, fbank.n_frames).expect("encode");

        eprintln!(
            "firered encoder parity: frames={} hidden={} frame0_first8={:?}",
            output.frame_count,
            output.hidden_size,
            &output.rows[..8.min(output.rows.len())]
        );

        assert_eq!(output.frame_count, 275);
        assert_eq!(output.hidden_size, 1280);

        // Full frame-0 (all 1280 dims) fp32 PyTorch reference against the real
        // v2 checkpoint -- see the module doc above ("Pin history" /
        // "v2 reference generation" / "Evidence chain") for provenance and
        // why the bound is two-part (max + mean) instead of a single max.
        const REFERENCE_BYTES: &[u8] =
            include_bytes!("testdata/firered_aed_v2_encoder_frame0_reference.f32");
        assert_eq!(REFERENCE_BYTES.len(), metadata.d_model * 4);
        let expected_frame0: Vec<f32> = REFERENCE_BYTES
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4-byte chunk")))
            .collect();

        let actual_frame0 = &output.rows[..metadata.d_model];
        let diffs: Vec<f32> = actual_frame0
            .iter()
            .zip(expected_frame0.iter())
            .map(|(&actual, &expected)| (actual - expected).abs())
            .collect();
        let max_abs_diff = diffs.iter().copied().fold(0.0_f32, f32::max);
        let mean_abs_diff = diffs.iter().sum::<f32>() / diffs.len() as f32;
        eprintln!(
            "firered encoder parity: max_abs_diff={max_abs_diff} mean_abs_diff={mean_abs_diff}"
        );

        assert!(
            max_abs_diff < 0.4,
            "frame0 max_abs_diff too large: {max_abs_diff} (see module doc evidence chain)"
        );
        assert!(
            mean_abs_diff < 0.15,
            "frame0 mean_abs_diff too large: {mean_abs_diff} -- unlike max_abs_diff, this bound \
             is NOT dominated by massive-activation channels (one outlier channel out of 1280 \
             barely moves it), so crossing it is a real regression signal, not checkpoint noise"
        );
    }
}
