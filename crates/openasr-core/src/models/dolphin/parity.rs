//! Dev parity harness for the Dolphin `small.cn` E-Branchformer encoder.
//!
//! Loads the reference weights (safetensors) and golden fixtures from the local
//! publish scratch dir, runs the ggml encoder graph on CPU, and prints max/mean
//! abs diff vs the PyTorch reference after subsampling and after each block. It
//! is `#[ignore]` because the 866 MB weights live under `tmp/` (never committed);
//! run it explicitly with:
//!
//! ```text
//! cargo test -p openasr-core dolphin_encoder_parity -- --ignored --nocapture
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::ggml_runtime::GgmlCpuGraphBackend;
use crate::models::parity::{TensorDiff, tensor_diff};

use super::decoder_graph::{DolphinDecoderConfig, decode_prompt_logits};
use super::encoder_graph::{DolphinEncoderConfig, encode};

fn root() -> Option<PathBuf> {
    match crate::testing::external_test_fixture_path(
        "OPENASR_DOLPHIN_PARITY_ROOT",
        "Dolphin parity fixture directory",
    ) {
        Ok(path) => Some(path),
        Err(skip) => {
            eprintln!("skipping: {skip}");
            None
        }
    }
}

// --- minimal safetensors reader (all tensors f32) --------------------------

fn load_safetensors_f32(path: &Path) -> HashMap<String, Vec<f32>> {
    let bytes = std::fs::read(path).expect("read safetensors");
    assert!(bytes.len() >= 8, "safetensors too short");
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header_end = 8 + header_len;
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[8..header_end]).expect("parse safetensors header");
    let obj = header.as_object().expect("header object");

    let mut out = HashMap::new();
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta["dtype"].as_str().expect("dtype");
        assert_eq!(
            dtype, "F32",
            "expected all-f32 weights, got {dtype} for {name}"
        );
        let offsets = meta["data_offsets"].as_array().expect("data_offsets");
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        let raw = &bytes[header_end + start..header_end + end];
        assert!(
            raw.len().is_multiple_of(4),
            "tensor {name} not 4-byte aligned"
        );
        let values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.insert(name.clone(), values);
    }
    out
}

/// Like [`load_safetensors_f32`] but only materializes tensors whose name starts
/// with `prefix`. `full.safetensors` carries the whole 1.7 GB state dict; the
/// decoder harness only needs the `decoder.*` namespace, so filtering keeps the
/// working set small.
fn load_safetensors_f32_prefixed(path: &Path, prefix: &str) -> HashMap<String, Vec<f32>> {
    let bytes = std::fs::read(path).expect("read safetensors");
    assert!(bytes.len() >= 8, "safetensors too short");
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header_end = 8 + header_len;
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[8..header_end]).expect("parse safetensors header");
    let obj = header.as_object().expect("header object");

    let mut out = HashMap::new();
    for (name, meta) in obj {
        if name == "__metadata__" || !name.starts_with(prefix) {
            continue;
        }
        let dtype = meta["dtype"].as_str().expect("dtype");
        assert_eq!(dtype, "F32", "expected f32 weights, got {dtype} for {name}");
        let offsets = meta["data_offsets"].as_array().expect("data_offsets");
        let start = offsets[0].as_u64().unwrap() as usize;
        let end = offsets[1].as_u64().unwrap() as usize;
        let raw = &bytes[header_end + start..header_end + end];
        assert!(
            raw.len().is_multiple_of(4),
            "tensor {name} not 4-byte aligned"
        );
        let values: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.insert(name.clone(), values);
    }
    out
}

// --- minimal .npy reader (little-endian f32) -------------------------------

fn load_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).expect("read npy");
    assert_eq!(&bytes[..6], b"\x93NUMPY", "npy magic");
    let major = bytes[6];
    let header_len = if major == 1 {
        u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize
    } else {
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize
    };
    let header_start = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .expect("npy header utf8");
    assert!(header.contains("'<f4'"), "expected <f4 npy, got {header}");
    assert!(
        header.contains("'fortran_order': False"),
        "expected C order"
    );

    let shape_start = header.find("'shape':").expect("shape key");
    let paren = header[shape_start..].find('(').unwrap() + shape_start;
    let close = header[paren..].find(')').unwrap() + paren;
    let shape: Vec<usize> = header[paren + 1..close]
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();

    let data_start = header_start + header_len;
    let values: Vec<f32> = bytes[data_start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (shape, values)
}

// Check in execution order, with the actual gates rather than a separate
// reporting threshold. Stop before a downstream failure masks the cause.
fn check_encoder_taps(
    after_subsample: &[f32],
    blocks: &[Vec<f32>],
    encoder_out: &[f32],
    golden: impl Fn(&str) -> Vec<f32>,
) {
    let compare = |stage: &str, actual: &[f32]| {
        println!("checking {stage}");
        let diff = tensor_diff(actual, &golden(stage));
        println!("{stage}: {diff:?}");
        diff
    };
    // Subsampling applies sqrt(d_model) scaling without a final LayerNorm.
    // Retain both its inclusive absolute cap and its strict relative gate.
    let sub = compare("enc_after_subsample", after_subsample);
    assert!(
        sub.max_abs <= 1.0e-2 && sub.relative_max < 1.0e-4,
        "first divergence at after_subsample: {sub:?}"
    );
    for (i, block) in blocks.iter().enumerate() {
        let diff = compare(&format!("enc_block{i}"), block);
        assert!(
            diff.max_abs < 1.0e-3,
            "first divergence at block{i}: {diff:?}"
        );
    }
    let output = compare("encoder_out", encoder_out);
    assert!(
        output.max_abs < 1.0e-3,
        "first divergence at encoder_out: {output:?}"
    );
}

#[test]
#[should_panic(expected = "first divergence at after_subsample")]
fn relative_subsample_failure_precedes_a_larger_block_error() {
    check_encoder_taps(&[1.005], &[vec![2.0]], &[1.0], |_| vec![1.0]);
}

#[test]
#[should_panic(expected = "first divergence at after_subsample")]
fn subsample_absolute_cap_still_applies_at_large_scale() {
    check_encoder_taps(&[1000.02], &[vec![1000.0]], &[1000.0], |_| vec![1000.0]);
}

#[test]
fn matching_taps_use_the_reference_fixture_names() {
    check_encoder_taps(&[1.0], &[vec![2.0]], &[3.0], |stage| match stage {
        "enc_after_subsample" => vec![1.0],
        "enc_block0" => vec![2.0],
        "encoder_out" => vec![3.0],
        _ => panic!("unexpected tap: {stage}"),
    });
}

#[test]
#[should_panic(expected = "first divergence at block1")]
fn first_failing_block_uses_the_strict_parity_bound() {
    check_encoder_taps(&[0.0], &[vec![0.0], vec![1.0e-3]], &[1.0], |_| vec![0.0]);
}

#[test]
#[ignore = "requires local 866MB Dolphin weights under tmp/publish (not committed)"]
fn dolphin_encoder_parity() {
    let Some(root) = root() else {
        return;
    };
    let weights_path = root.join("weights/encoder.safetensors");
    if !weights_path.exists() {
        eprintln!("skip: {weights_path:?} not present");
        return;
    }

    let weights = load_safetensors_f32(&weights_path);
    let (in_shape, features) = load_npy_f32(&root.join("golden/logmel_feats_cmvn.npy"));
    assert_eq!(
        in_shape.len(),
        3,
        "expected (1, T, 80) input, got {in_shape:?}"
    );
    let frames_in = in_shape[1];
    let feat_dim = in_shape[2];

    let config = DolphinEncoderConfig::small_cn();
    assert_eq!(feat_dim, config.feature_dim, "feature dim mismatch");

    // Parity is CPU-locked: the golden fixtures are bit-exact against the CPU
    // graph; the backend param exists so the runtime can pick Metal, not the gate.
    let output = encode(
        &config,
        &weights,
        &features,
        frames_in,
        GgmlCpuGraphBackend::Cpu,
        // This harness reads `after_subsample` + every per-block tap below, so
        // it must opt in (see `encode`'s doc comment, P6).
        true,
    )
    .expect("encode");

    println!("== Dolphin E-Branchformer encoder parity ==");
    println!(
        "input frames {frames_in} -> subsampled {} (dim {})",
        output.frames, output.dim
    );

    assert_eq!(
        output.blocks.len(),
        config.num_blocks,
        "missing encoder taps"
    );
    check_encoder_taps(
        &output.after_subsample,
        &output.blocks,
        &output.encoder_out,
        |stage| load_npy_f32(&root.join(format!("golden/{stage}.npy"))).1,
    );
}

/// Canonical Dolphin decode prefix (OWSM-style): sos + lang + region + task +
/// timestamp = `<sos><zh><SICHUAN><asr><notimestamp>`. The golden
/// `decoder_step0_logits` is the distribution predicting the first content token
/// given this whole prompt (the last row of the teacher-forced prompt logits).
const DECODER_PROMPT: [u32; 5] = [2, 5, 10, 4, 109];

#[test]
#[ignore = "requires local Dolphin full.safetensors + golden under tmp/publish (not committed)"]
fn dolphin_decoder_parity() {
    let Some(root) = root() else {
        return;
    };
    let weights_path = root.join("weights/full.safetensors");
    let encoder_out_path = root.join("golden/encoder_out.npy");
    let step0_path = root.join("golden/decoder_step0_logits.npy");
    if !weights_path.exists() || !step0_path.exists() {
        eprintln!("skip: dolphin decoder weights/golden not present under {root:?}");
        return;
    }

    let weights = load_safetensors_f32_prefixed(&weights_path, "decoder.");
    let (enc_shape, encoder_out) = load_npy_f32(&encoder_out_path);
    assert_eq!(enc_shape.len(), 3, "expected (1,T',768), got {enc_shape:?}");
    let frames = enc_shape[1];
    let d_model = enc_shape[2];

    let config = DolphinDecoderConfig::small_cn();
    assert_eq!(d_model, config.d_model, "encoder hidden mismatch");

    let output = decode_prompt_logits(
        &config,
        &weights,
        &encoder_out,
        frames,
        &DECODER_PROMPT,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("dolphin decoder");
    assert_eq!(output.token_count, DECODER_PROMPT.len());
    assert_eq!(output.vocab_size, config.vocab_size);

    let actual = output.last_token_logits();
    let (gshape, golden) = load_npy_f32(&step0_path);
    assert_eq!(gshape, vec![config.vocab_size], "golden step0 shape");

    let TensorDiff {
        max_abs: max,
        mean_abs: mean,
        relative_max: rel,
    } = tensor_diff(actual, &golden);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                if x > bv { (i, x) } else { (bi, bv) }
            })
            .0
    };
    println!("== Dolphin Transformer decoder parity (first content step) ==");
    println!(
        "prompt {DECODER_PROMPT:?} -> {frames} encoder frames, {} tokens",
        output.token_count
    );
    println!(
        "decoder_step0 : max {max:.3e}  mean {mean:.3e}  rel {rel:.3e}  \
         argmax actual={} golden={} (expect 3805)",
        argmax(actual),
        argmax(&golden)
    );

    // The decoder graph is assembled entirely in f32 (attention via
    // mul_mat/soft_max_ext/mul_mat, no f16 KV cache), so it reproduces the
    // PyTorch reference down to the f32 accumulation-order noise floor. Gate at
    // the task's 1e-3 bound; an algorithmic divergence (wrong scale, mask,
    // norm placement, cross-attn source) blows this up by orders of magnitude.
    assert_eq!(
        argmax(actual),
        argmax(&golden),
        "decoder first content token mismatch"
    );
    assert!(
        max < 1.0e-3,
        "decoder_step0 max abs diff {max:.3e} exceeds the 1e-3 parity bound"
    );
}

// --- Hotword deep-biasing parity --------------------------------------------

/// Cross-checks the Rust `context_module.*` fusion against
/// `work/hotword_parity.py`'s PyTorch reference for the same checkpoint + clip:
/// the "no hotword"/"with hotword 河" end-to-end demo where the un-biased
/// `attention_rescoring` gets the 河/和 homophone wrong (matches
/// `executor::tests::REFERENCE_RESCORING_TEXT`) and the hotword-biased decode
/// gets it right (matches `executor::tests::REFERENCE_WSC_TEXT`).
///
/// `#[ignore]`: needs `weights/full.safetensors` and the
/// `golden/hotword_*.npy` fixtures produced by
/// `work/hotword_parity.py` (both gitignored, local-only). Run with:
/// `cargo test -p openasr-core dolphin_hotword_context_parity -- --ignored --nocapture`
#[test]
#[ignore = "requires local Dolphin full.safetensors + hotword_parity.py golden under tmp/publish (not committed)"]
fn dolphin_hotword_context_parity() {
    use super::hotword_context::{
        CONTEXT_MODULE_WORD_EMBEDDING_TENSOR_NAME, apply_hotword_deep_biasing,
        encode_hotword_context_embeddings, encode_hotword_context_embeddings_ggml,
    };

    let Some(root) = root() else {
        return;
    };
    let weights_path = root.join("weights/full.safetensors");
    let context_emb_path = root.join("golden/hotword_context_emb.npy");
    if !weights_path.exists() || !context_emb_path.exists() {
        eprintln!(
            "skip: dolphin weights/hotword golden not present under {root:?} \
             (run work/hotword_parity.py first)"
        );
        return;
    }

    let weights = load_safetensors_f32_prefixed(&weights_path, "context_module.");

    // The golden fixture's hotword list: [no-bias `[0]`, "河" -> token id 6371].
    let hotword_token_ids: Vec<Vec<u32>> = vec![vec![6371]];
    let context_emb =
        encode_hotword_context_embeddings(&weights, &hotword_token_ids).expect("context emb");

    let (ctx_shape, golden_ctx) = load_npy_f32(&context_emb_path);
    assert_eq!(ctx_shape, vec![2, 768], "golden context_emb shape");
    let TensorDiff {
        max_abs: ctx_max,
        mean_abs: ctx_mean,
        relative_max: ctx_rel,
    } = tensor_diff(&context_emb, &golden_ctx);
    println!("== Dolphin hotword context_emb parity ==");
    println!("context_emb : max {ctx_max:.3e}  mean {ctx_mean:.3e}  rel {ctx_rel:.3e}");
    assert!(
        ctx_max < 1.0e-3,
        "context_emb max abs diff {ctx_max:.3e} exceeds the 1e-3 parity bound"
    );
    let vocab_size = weights
        .get(CONTEXT_MODULE_WORD_EMBEDDING_TENSOR_NAME)
        .expect("hotword embedding")
        .len()
        / 768;
    let graph_context = encode_hotword_context_embeddings_ggml(
        &weights,
        &hotword_token_ids,
        vocab_size,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("CPU graph context emb");
    let graph_ctx_max = tensor_diff(&graph_context, &golden_ctx).max_abs;
    assert!(
        graph_ctx_max < 1.0e-3,
        "CPU graph context_emb max abs diff {graph_ctx_max:.3e} exceeds the 1e-3 parity bound"
    );

    let (enc_shape, encoder_out_unbiased) =
        load_npy_f32(&root.join("golden/hotword_encoder_out_unbiased.npy"));
    assert_eq!(
        enc_shape,
        vec![58, 768],
        "golden encoder_out_unbiased shape"
    );
    let frames = enc_shape[0];

    let biased = apply_hotword_deep_biasing(
        &weights,
        &encoder_out_unbiased,
        frames,
        &context_emb,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("hotword biasing fusion");

    let (biased_shape, golden_biased) =
        load_npy_f32(&root.join("golden/hotword_encoder_out_biased.npy"));
    assert_eq!(
        biased_shape,
        vec![58, 768],
        "golden encoder_out_biased shape"
    );
    let TensorDiff {
        max_abs: bias_max,
        mean_abs: bias_mean,
        relative_max: bias_rel,
    } = tensor_diff(&biased, &golden_biased);
    println!("biased encoder_out : max {bias_max:.3e}  mean {bias_mean:.3e}  rel {bias_rel:.3e}");
    assert!(
        bias_max < 1.0e-3,
        "biased encoder_out max abs diff {bias_max:.3e} exceeds the 1e-3 parity bound"
    );

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let telemetry = crate::ggml_runtime::GgmlExecutionTelemetryCollector::new();
        let guard = telemetry.install();
        let metal_context = encode_hotword_context_embeddings_ggml(
            &weights,
            &hotword_token_ids,
            vocab_size,
            GgmlCpuGraphBackend::Metal,
        )
        .expect("Metal graph context emb");
        let metal_biased = apply_hotword_deep_biasing(
            &weights,
            &encoder_out_unbiased,
            frames,
            &metal_context,
            GgmlCpuGraphBackend::Metal,
        )
        .expect("Metal hotword fusion");
        drop(guard);
        let metal_ctx_max = tensor_diff(&metal_context, &golden_ctx).max_abs;
        let metal_bias_max = tensor_diff(&metal_biased, &golden_biased).max_abs;
        assert!(
            metal_ctx_max < 5.0e-3,
            "Metal context_emb max abs diff {metal_ctx_max:.3e} exceeds 5e-3"
        );
        assert!(
            metal_bias_max < 1.0e-2,
            "Metal biased encoder_out max abs diff {metal_bias_max:.3e} exceeds 1e-2"
        );
        let summary = telemetry.snapshot();
        assert!(
            !summary.observed_compute_nodes_by_backend.is_empty()
                && summary
                    .observed_compute_nodes_by_backend
                    .keys()
                    .all(|backend| backend.starts_with("MTL") || backend.contains("Metal")),
            "Dolphin hotword neural compute escaped Metal: {:?}",
            summary.observed_compute_nodes_by_backend
        );
    }
}
