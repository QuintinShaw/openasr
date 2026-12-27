//! Single-sequence offline Zapformer attention. This is not a streaming path.

use super::zapformer_graph::encoder_matmul;
use super::zapformer_graph::{attention_gate, rms_norm};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error,
    GgmlCpuTensor as Tensor, GgmlFlashAttentionPrecision,
};

#[derive(Clone, Copy)]
pub(crate) struct AttentionShape {
    pub channels: usize,
    pub frames: usize,
    pub valid_frames: usize,
    pub heads: usize,
    pub query_dim: usize,
    pub value_dim: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionWeights<'a> {
    pub norm: Tensor<'a>,
    pub qk_weight: Tensor<'a>,
    pub qk_bias: Tensor<'a>,
    pub vg_weight: Tensor<'a>,
    pub vg_bias: Tensor<'a>,
    pub out_weight: Tensor<'a>,
    pub out_bias: Tensor<'a>,
    /// Selected upstream RoPE tables in [query_dim/2, frames] layout, F32.
    pub cos: Tensor<'a>,
    pub sin: Tensor<'a>,
}

fn checked_product(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::UnsupportedInputs {
        reason: "zapformer attention dimension overflow",
    })
}

/// Apply the stored, interleaved upstream rotation rather than regenerating
/// frequencies: the original tables can have F16 rounding.
pub(super) fn rope<'a>(
    graph: &Graph<'a>,
    x: Tensor<'a>,
    cos: Tensor<'a>,
    sin: Tensor<'a>,
    shape: AttentionShape,
) -> Result<Tensor<'a>, Error> {
    let half = shape.query_dim / 2;
    let head_stride = checked_product(shape.query_dim, 4)?;
    let frame_stride = checked_product(head_stride, shape.heads)?;
    let x = graph.reshape_3d(x, shape.query_dim, shape.heads, shape.frames)?;
    let even = graph.view_4d(
        x,
        1,
        half,
        shape.heads,
        shape.frames,
        8,
        head_stride,
        frame_stride,
        0,
    )?;
    let odd = graph.view_4d(
        x,
        1,
        half,
        shape.heads,
        shape.frames,
        8,
        head_stride,
        frame_stride,
        4,
    )?;
    let even = graph.cont(even)?;
    let odd = graph.cont(odd)?;
    let cos = graph.reshape_4d(cos, 1, half, 1, shape.frames)?;
    let sin = graph.reshape_4d(sin, 1, half, 1, shape.frames)?;
    let real = graph.sub(graph.mul(even, cos)?, graph.mul(odd, sin)?)?;
    let imag = graph.add(graph.mul(even, sin)?, graph.mul(odd, cos)?)?;
    let pairs = graph.concat(real, imag, 0)?;
    graph.reshape_3d(pairs, shape.query_dim, shape.heads, shape.frames)
}

pub(super) fn slice_projection<'a>(
    graph: &Graph<'a>,
    projected: Tensor<'a>,
    width: usize,
    parts: usize,
    index: usize,
    frames: usize,
) -> Result<Tensor<'a>, Error> {
    let stride = checked_product(checked_product(width, parts)?, 4)?;
    let offset = checked_product(checked_product(width, index)?, 4)?;
    graph.cont(graph.view_2d(projected, width, frames, stride, offset)?)
}

fn use_offline_flash(backend: GgmlCpuGraphBackend, shape: AttentionShape) -> bool {
    // CPU cancellation is polled between graph nodes. Keep the separate
    // quadratic products and their cancellation fences on longer requests.
    const MAX_FUSED_QUERY_FRAMES: usize = 1024;
    backend == GgmlCpuGraphBackend::Cpu
        && shape.query_dim == shape.value_dim
        && shape.frames <= MAX_FUSED_QUERY_FRAMES
}

/// Offline, unwindowed attention for one nonempty sequence. Padded query rows
/// are retained; padded keys are excluded exactly as in the upstream mask.
/// A zero-length sequence is rejected: upstream's all-masked fallback is not
/// represented by this entry point. The two inputs must be distinct layer
/// states: pre-FF1 for Q/K and post-FF1 for V/gates.
pub(crate) fn offline_attention<'a>(
    graph: &Graph<'a>,
    x_qk: Tensor<'a>,
    x_vg: Tensor<'a>,
    weights: AttentionWeights<'a>,
    shape: AttentionShape,
) -> Result<Tensor<'a>, Error> {
    if shape.channels == 0
        || shape.frames == 0
        || shape.valid_frames == 0
        || shape.valid_frames > shape.frames
        || shape.heads == 0
        || shape.query_dim == 0
        || !shape.query_dim.is_multiple_of(2)
        || shape.value_dim == 0
    {
        return Err(Error::UnsupportedInputs {
            reason: "zapformer attention requires positive dimensions, even query width and a nonempty valid prefix",
        });
    }
    let qwidth = checked_product(shape.heads, shape.query_dim)?;
    let vwidth = checked_product(shape.heads, shape.value_dim)?;
    let qk_width = checked_product(qwidth, 2)?;
    let vg_width = checked_product(vwidth, 3)?;
    let qk_bias = graph.reshape_1d(weights.qk_bias, qk_width)?;
    let vg_bias = graph.reshape_1d(weights.vg_bias, vg_width)?;
    let out_bias = graph.reshape_1d(weights.out_bias, shape.channels)?;
    let x_qk = rms_norm(graph, x_qk, weights.norm, shape.channels, shape.frames)?;
    let x_vg = graph.reshape_2d(x_vg, shape.channels, shape.frames)?;
    let qk = encoder_matmul(graph, weights.qk_weight, x_qk)?;
    let qk = graph.reshape_2d(qk, qk_width, shape.frames)?;
    let qk = graph.add(qk, qk_bias)?;
    let vg = encoder_matmul(graph, weights.vg_weight, x_vg)?;
    let vg = graph.reshape_2d(vg, vg_width, shape.frames)?;
    let vg = graph.add(vg, vg_bias)?;
    let q = slice_projection(graph, qk, qwidth, 2, 0, shape.frames)?;
    let k = slice_projection(graph, qk, qwidth, 2, 1, shape.frames)?;
    let v = slice_projection(graph, vg, vwidth, 3, 0, shape.frames)?;
    let gate_in = slice_projection(graph, vg, vwidth, 3, 1, shape.frames)?;
    let gate_out = slice_projection(graph, vg, vwidth, 3, 2, shape.frames)?;
    let q = rope(graph, q, weights.cos, weights.sin, shape)?;
    let k = rope(graph, k, weights.cos, weights.sin, shape)?;
    let flash = use_offline_flash(graph.backend_kind(), shape);
    // Slice the valid prefix of K/V without dropping padded query frames.
    let k = graph.reshape_2d(k, qwidth, shape.frames)?;
    let k = graph.view_2d(
        k,
        qwidth,
        shape.valid_frames,
        checked_product(qwidth, 4)?,
        0,
    )?;
    let k = if flash { k } else { graph.cont(k)? };
    let k = graph.reshape_3d(k, shape.query_dim, shape.heads, shape.valid_frames)?;
    let v = attention_gate(graph, v, gate_in, vwidth, shape.frames)?;
    let v = graph.view_2d(
        v,
        vwidth,
        shape.valid_frames,
        checked_product(vwidth, 4)?,
        0,
    )?;
    let v = if flash { v } else { graph.cont(v)? };
    let v = graph.reshape_3d(v, shape.value_dim, shape.heads, shape.valid_frames)?;
    let scale = (shape.query_dim as f32).sqrt().recip();
    let attended = attend_valid_prefix(graph, q, k, v, scale, flash)?;
    let attended = graph.reshape_2d(attended, vwidth, shape.frames)?;
    let attended = attention_gate(graph, attended, gate_out, vwidth, shape.frames)?;
    let output = encoder_matmul(graph, weights.out_weight, attended)?;
    let output = graph.reshape_2d(output, shape.channels, shape.frames)?;
    graph.add(output, out_bias)
}

// Inputs use [head_width, heads, time]; K/V contain only valid frames.
fn attend_valid_prefix<'a>(
    graph: &Graph<'a>,
    q: Tensor<'a>,
    k: Tensor<'a>,
    v: Tensor<'a>,
    scale: f32,
    flash: bool,
) -> Result<Tensor<'a>, Error> {
    let q = graph.permute(q, 0, 2, 1, 3)?;
    let k = graph.permute(k, 0, 2, 1, 3)?;
    if flash {
        let v = graph.permute(v, 0, 2, 1, 3)?;
        graph.flash_attn_ext_with_precision(
            q,
            k,
            v,
            None,
            scale,
            0.0,
            0.0,
            GgmlFlashAttentionPrecision::F32,
        )
    } else {
        let scores = encoder_matmul(graph, graph.cont(k)?, graph.cont(q)?)?;
        let probs = graph.soft_max_ext(scores, None, scale, 0.0)?;
        let v = graph.cont(graph.permute(v, 1, 2, 0, 3)?)?;
        let attended = encoder_matmul(graph, v, probs)?;
        graph.cont(graph.permute(attended, 0, 2, 1, 3)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};

    fn seq(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + salt) % 17) as i32 - 8) as f32 / 10.0)
            .collect()
    }
    const COS: [f32; 6] = [1., 1., 0.540_302_34, 0.999_95, -0.416_146_84, 0.999_8];
    const SIN: [f32; 6] = [
        0.,
        0.,
        0.841_470_96,
        0.009_999_833,
        0.909_297_4,
        0.019_998_666,
    ];
    const SHAPE: AttentionShape = AttentionShape {
        channels: 4,
        frames: 3,
        valid_frames: 3,
        heads: 2,
        query_dim: 4,
        value_dim: 2,
    };

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() < 3e-6,
                "index {index}: actual {a}, expected {e}"
            );
        }
    }

    #[test]
    fn interleaved_rope_matches_upstream_tables_for_multiple_heads() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let x = graph.new_tensor_2d_f32(8, 3, "x").unwrap();
        let cos = graph.new_tensor_2d_f32(2, 3, "cos").unwrap();
        let sin = graph.new_tensor_2d_f32(2, 3, "sin").unwrap();
        for t in [x, cos, sin] {
            graph.set_input(t).unwrap();
        }
        let rotated = rope(&graph, x, cos, sin, SHAPE).unwrap();
        graph.set_output(rotated).unwrap();
        graph.set_f32_slice(x, &seq(24, 10), "x").unwrap();
        graph.set_f32_slice(cos, &COS, "cos").unwrap();
        graph.set_f32_slice(sin, &SIN, "sin").unwrap();
        let out = graph.compute_output_f32(rotated, 24).unwrap();
        // Frozen upstream apply_rope output using RoPETable(4, 3).
        assert_close(
            &out,
            &[
                0.2,
                -0.8,
                -0.1,
                0.6,
                -0.4,
                0.3,
                -0.7,
                0.,
                0.630_652_9,
                0.426_938_95,
                0.405_979_9,
                -0.595_970_1,
                -0.619_146_5,
                0.516_389,
                -0.204_989_93,
                0.497_975_02,
                0.026_213_944,
                -0.537_878_1,
                -0.797_840_2,
                -0.115_978_94,
                0.114_030_84,
                0.712_037_2,
                0.313_939_1,
                -0.693_860_4,
            ],
        );
    }

    #[test]
    fn f32_flash_matches_explicit_attention_with_shorter_kv_prefix() {
        const DIM: usize = 32;
        const HEADS: usize = 2;
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        for (frames, valid) in [(3, 3), (3, 1), (67, 65), (1024, 1009)] {
            let mut graph = runner.start_graph();
            let q = graph
                .new_tensor_3d_f32(DIM, HEADS, frames, "queries")
                .unwrap();
            let k = graph.new_tensor_3d_f32(DIM, HEADS, valid, "keys").unwrap();
            let v = graph
                .new_tensor_3d_f32(DIM, HEADS, valid, "values")
                .unwrap();
            for t in [q, k, v] {
                graph.set_input(t).unwrap();
            }
            let scale = (DIM as f32).sqrt().recip();
            let flash = attend_valid_prefix(&graph, q, k, v, scale, true).unwrap();
            let reference = attend_valid_prefix(&graph, q, k, v, scale, false).unwrap();
            graph.set_output(flash).unwrap();
            graph.set_output(reference).unwrap();
            for (t, count, seed) in [(q, frames, 1), (k, valid, 2), (v, valid, 3)] {
                graph
                    .set_f32_slice(t, &seq(DIM * HEADS * count, seed), "attention input")
                    .unwrap();
            }
            let len = DIM * HEADS * frames;
            let results = graph
                .compute_outputs_f32(&[(flash, len), (reference, len)])
                .unwrap();
            assert_close(&results[0], &results[1]);
        }
    }

    #[test]
    fn offline_flash_cutoff_counts_queries_and_preserves_fallback() {
        let at_limit = AttentionShape {
            frames: 1024,
            valid_frames: 1,
            value_dim: SHAPE.query_dim,
            ..SHAPE
        };
        assert!(use_offline_flash(GgmlCpuGraphBackend::Cpu, at_limit));
        assert!(!use_offline_flash(GgmlCpuGraphBackend::Metal, at_limit));
        assert!(!use_offline_flash(GgmlCpuGraphBackend::Cpu, SHAPE));
        assert!(!use_offline_flash(
            GgmlCpuGraphBackend::Cpu,
            AttentionShape {
                frames: 1025,
                ..at_limit
            },
        ));
    }

    #[test]
    fn offline_flash_attention_keeps_native_cancellation() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let x = graph
            .new_tensor_3d_f32(32, 2, 21, "queries, keys, values")
            .unwrap();
        graph.set_input(x).unwrap();
        let flash = attend_valid_prefix(&graph, x, x, x, 32_f32.sqrt().recip(), true).unwrap();
        let out = graph.scale(flash, 2.0).unwrap();
        graph.set_output(out).unwrap();
        graph.set_f32_slice(x, &seq(32 * 2 * 21, 1), "qkv").unwrap();
        let canceled = Arc::new(AtomicBool::new(false));
        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&canceled);
        crate::ggml_runtime::cancel_after_native_polls_for_test(2);
        assert!(matches!(
            graph.compute_output_f32(out, 32 * 2 * 21),
            Err(Error::Aborted)
        ));
        assert!(canceled.load(Ordering::Acquire));
    }

    #[test]
    fn offline_attention_matches_upstream_with_and_without_padding() {
        for (valid, expected) in [
            (
                1,
                [
                    -0.148_262_62,
                    0.622_074_66,
                    -0.342_176_88,
                    0.238_434_72,
                    -0.140_002_01,
                    0.611_637_83,
                    -0.340_170_56,
                    0.249_081_1,
                    -0.154_326_17,
                    0.635_844_47,
                    -0.352_260_77,
                    0.235_541_55,
                ],
            ),
            (
                2,
                [
                    -0.127_354,
                    0.431_769_52,
                    -0.242_053_24,
                    0.246_336_56,
                    -0.105_622_99,
                    0.432_316_72,
                    -0.231_074_54,
                    0.271_283_63,
                    -0.127_246_75,
                    0.562_047_84,
                    -0.315_178_42,
                    0.262_113_15,
                ],
            ),
            (
                3,
                [
                    -0.025_773_115,
                    0.504_442_45,
                    -0.428_883_9,
                    0.395_796,
                    -0.029_695_518,
                    0.549_012_9,
                    -0.418_165_33,
                    0.386_609_85,
                    -0.026_016_787,
                    0.605_119_65,
                    -0.439_217_4,
                    0.387_852_55,
                ],
            ),
        ] {
            let mut runner =
                GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
            let mut graph = runner.start_graph();
            let xq = graph.new_tensor_2d_f32(4, 3, "xq").unwrap();
            let xv = graph.new_tensor_2d_f32(4, 3, "xv").unwrap();
            let norm = graph.new_tensor_1d_f32(4, "norm").unwrap();
            let qkw = graph.new_tensor_2d_f32(4, 16, "qkw").unwrap();
            let qkb = graph.new_tensor_1d_f32(16, "qkb").unwrap();
            let vgw = graph.new_tensor_2d_f32(4, 12, "vgw").unwrap();
            let vgb = graph.new_tensor_1d_f32(12, "vgb").unwrap();
            let ow = graph.new_tensor_2d_f32(4, 4, "ow").unwrap();
            let ob = graph.new_tensor_1d_f32(4, "ob").unwrap();
            let cos = graph.new_tensor_2d_f32(2, 3, "cos").unwrap();
            let sin = graph.new_tensor_2d_f32(2, 3, "sin").unwrap();
            for t in [xq, xv, norm, qkw, qkb, vgw, vgb, ow, ob, cos, sin] {
                graph.set_input(t).unwrap();
            }
            let output = offline_attention(
                &graph,
                xq,
                xv,
                AttentionWeights {
                    norm,
                    qk_weight: qkw,
                    qk_bias: qkb,
                    vg_weight: vgw,
                    vg_bias: vgb,
                    out_weight: ow,
                    out_bias: ob,
                    cos,
                    sin,
                },
                AttentionShape {
                    valid_frames: valid,
                    ..SHAPE
                },
            )
            .unwrap();
            graph.set_output(output).unwrap();
            for (t, values, name) in [
                (xq, seq(12, 8), "xq"),
                (xv, seq(12, 9), "xv"),
                (norm, seq(4, 1), "norm"),
                (qkw, seq(64, 2), "qkw"),
                (qkb, seq(16, 3), "qkb"),
                (vgw, seq(48, 4), "vgw"),
                (vgb, seq(12, 5), "vgb"),
                (ow, seq(16, 6), "ow"),
                (ob, seq(4, 7), "ob"),
                (cos, COS.to_vec(), "cos"),
                (sin, SIN.to_vec(), "sin"),
            ] {
                graph.set_f32_slice(t, &values, name).unwrap();
            }
            let actual = graph.compute_output_f32(output, 12).unwrap();
            // Frozen ZapformerAttention.eval(), PyTorch F32, two heads.
            assert_close(&actual, &expected);
        }
    }

    #[test]
    fn rejects_empty_odd_and_overflowed_shapes() {
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let graph = runner.start_graph();
        let x = graph.new_tensor_1d_f32(1, "x").unwrap();
        let weights = AttentionWeights {
            norm: x,
            qk_weight: x,
            qk_bias: x,
            vg_weight: x,
            vg_bias: x,
            out_weight: x,
            out_bias: x,
            cos: x,
            sin: x,
        };
        for shape in [
            AttentionShape {
                valid_frames: 0,
                ..SHAPE
            },
            AttentionShape {
                valid_frames: 4,
                ..SHAPE
            },
            AttentionShape {
                query_dim: 3,
                ..SHAPE
            },
            AttentionShape {
                heads: usize::MAX,
                ..SHAPE
            },
        ] {
            assert!(offline_attention(&graph, x, x, weights, shape).is_err());
        }
    }

    /// Artifact-backed check, deliberately excluded from weight-free CI.
    #[test]
    #[ignore = "requires an official checkpoint and upstream reference output"]
    fn official_rnnt_layer0_attention_f16_weights_matches_pytorch() {
        use crate::models::local_source_import::{
            SafetensorsFile, decode_safetensors_payload_as_f16_bits,
            decode_safetensors_payload_as_f32,
        };
        let checkpoint = std::env::var("GIGAAM_ATTENTION_CHECKPOINT").expect("checkpoint path");
        let expected_path = std::env::var("GIGAAM_ATTENTION_REFERENCE").expect("reference path");
        let file = SafetensorsFile::open(checkpoint).unwrap();
        let prefix = "model.encoder.encoder.encoders.0.layers.0.self_attn.";
        let table = "model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.";
        let read_f32 = |name: &str, shape: &[u64]| {
            let t = file.tensor(name).unwrap();
            assert_eq!(t.shape, shape);
            assert_eq!(t.dtype, "F16");
            decode_safetensors_payload_as_f32(&t.name, &t.dtype, file.tensor_data(t).unwrap())
                .unwrap()
        };
        let read_f16 = |name: &str, shape: &[u64]| {
            let t = file.tensor(name).unwrap();
            assert_eq!(t.shape, shape);
            assert_eq!(t.dtype, "F16");
            decode_safetensors_payload_as_f16_bits(&t.name, &t.dtype, file.tensor_data(t).unwrap())
                .unwrap()
        };
        let mut runner =
            GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
        let mut graph = runner.start_graph();
        let xq = graph.new_tensor_2d_f32(768, 3, "xq").unwrap();
        let xv = graph.new_tensor_2d_f32(768, 3, "xv").unwrap();
        let norm = graph.new_tensor_1d_f32(768, "norm").unwrap();
        let qkw = graph.new_tensor_2d_f16(768, 768, "qkw").unwrap();
        let qkb = graph.new_tensor_1d_f32(768, "qkb").unwrap();
        let vgw = graph.new_tensor_2d_f16(768, 1152, "vgw").unwrap();
        let vgb = graph.new_tensor_1d_f32(1152, "vgb").unwrap();
        let ow = graph.new_tensor_2d_f16(384, 768, "ow").unwrap();
        let ob = graph.new_tensor_1d_f32(768, "ob").unwrap();
        let cos = graph.new_tensor_2d_f32(16, 3, "cos").unwrap();
        let sin = graph.new_tensor_2d_f32(16, 3, "sin").unwrap();
        for t in [xq, xv, norm, qkw, qkb, vgw, vgb, ow, ob, cos, sin] {
            graph.set_input(t).unwrap();
        }
        let shape = AttentionShape {
            channels: 768,
            frames: 3,
            valid_frames: 2,
            heads: 12,
            query_dim: 32,
            value_dim: 32,
        };
        let output = offline_attention(
            &graph,
            xq,
            xv,
            AttentionWeights {
                norm,
                qk_weight: qkw,
                qk_bias: qkb,
                vg_weight: vgw,
                vg_bias: vgb,
                out_weight: ow,
                out_bias: ob,
                cos,
                sin,
            },
            shape,
        )
        .unwrap();
        graph.set_output(output).unwrap();
        graph.set_f32_slice(xq, &seq(768 * 3, 8), "xq").unwrap();
        graph.set_f32_slice(xv, &seq(768 * 3, 9), "xv").unwrap();
        for (tensor, name, shape, label) in [
            (norm, "in_norm.weight", &[768_u64][..], "norm"),
            (qkb, "qk_in_proj.bias", &[768_u64][..], "qkb"),
            (vgb, "vg_in_proj.bias", &[1152_u64][..], "vgb"),
            (ob, "out_proj.bias", &[768_u64][..], "ob"),
        ] {
            graph
                .set_f32_slice(tensor, &read_f32(&format!("{prefix}{name}"), shape), label)
                .unwrap();
        }
        for (tensor, name, shape, label) in [
            (qkw, "qk_in_proj.weight", &[768_u64, 768][..], "qkw"),
            (vgw, "vg_in_proj.weight", &[1152_u64, 768][..], "vgw"),
            (ow, "out_proj.weight", &[768_u64, 384][..], "ow"),
        ] {
            graph
                .set_f16_bits_slice(tensor, &read_f16(&format!("{prefix}{name}"), shape), label)
                .unwrap();
        }
        for (tensor, name) in [(cos, "cos"), (sin, "sin")] {
            let values = read_f32(&format!("{table}{name}"), &[1, 1, 10000, 16]);
            graph.set_f32_slice(tensor, &values[..48], name).unwrap();
        }
        let actual = graph.compute_output_f32(output, 768 * 3).unwrap();
        let bytes = std::fs::read(expected_path).unwrap();
        assert_eq!(bytes.len(), actual.len() * 4);
        let expected: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert!(actual.iter().all(|x| x.is_finite()));
        assert!(expected.iter().all(|x| x.is_finite()));
        let max_error = actual
            .iter()
            .zip(expected)
            .map(|(&a, e)| (a - e).abs())
            .fold(0_f32, f32::max);
        eprintln!("official RNNT layer0 attention max_abs_error={max_error}");
        assert!(max_error < 0.000_05, "maximum absolute error {max_error}");
    }
}
