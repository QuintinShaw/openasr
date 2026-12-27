//! Artifact-backed numerical comparison of projection storage choices.
use super::*;
use crate::ggml_runtime::{
    GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphRunner,
    GgufWriteTensorType, dequantize_ggml_row_to_f32, ggml_row_size_bytes,
    quantize_f32_to_ggml_tensor_data,
};
use crate::models::local_source_import::{SafetensorsFile, decode_safetensors_payload_as_f16_bits};
use crate::nn::half::f16_bits_to_f32;

fn reference(
    weight: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    frames: usize,
    transpose: bool,
) -> Vec<f32> {
    let (input, output) = if transpose {
        (rows, cols)
    } else {
        (cols, rows)
    };
    assert_eq!(x.len(), input * frames);
    let mut result = vec![0.; output * frames];
    for frame in 0..frames {
        for o in 0..output {
            let mut sum = 0.;
            for i in 0..input {
                let index = if transpose {
                    i * cols + o
                } else {
                    o * cols + i
                };
                sum += weight[index] * x[frame * input + i];
            }
            result[frame * output + o] = sum;
        }
    }
    result
}

fn max_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().all(|v| v.is_finite()) && expected.iter().all(|v| v.is_finite()));
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}

fn decoded(bytes: &[u8], ty: i32, width: usize) -> Vec<f32> {
    let size = ggml_row_size_bytes(ty, width).unwrap();
    assert_eq!(bytes.len() % size, 0);
    let mut output = Vec::new();
    for row in bytes.chunks_exact(size) {
        dequantize_ggml_row_to_f32(ty, row, width, &mut output).unwrap();
    }
    output
}

fn relative_rms(actual: &[f32], expected: &[f32]) -> f64 {
    let err: f64 = actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum();
    let signal: f64 = expected.iter().map(|&x| (x as f64).powi(2)).sum();
    (err / signal).sqrt()
}

/// Quantization happens here in the test harness, not in an inference loader.
/// Both layouts are independently quantized from the original F16 values.
#[test]
#[ignore = "requires official checkpoint; explicit cpu/metal device selection"]
fn official_projection_directions_float_vs_native_quantized_pairs() {
    let file =
        SafetensorsFile::open(std::env::var("GIGAAM_PROJECTION_CHECKPOINT").unwrap()).unwrap();
    let backend = match std::env::var("GIGAAM_PROJECTION_BACKEND").as_deref() {
        Ok("cpu") => GgmlCpuGraphBackend::Cpu,
        Ok("metal") => GgmlCpuGraphBackend::Metal,
        _ => panic!("set GIGAAM_PROJECTION_BACKEND to cpu or metal"),
    };
    for (stack, cols, rows) in [(0, 768, 768), (1, 1536, 1024), (2, 768, 768)] {
        let name = format!("model.encoder.encoder.encoders.{stack}.proj.weight");
        let header = file.tensor(&name).unwrap();
        assert_eq!(header.shape, &[rows as u64, cols as u64]);
        assert_eq!(header.dtype, "F16");
        let bits = decode_safetensors_payload_as_f16_bits(
            &name,
            &header.dtype,
            file.tensor_data(header).unwrap(),
        )
        .unwrap();
        let weight: Vec<f32> = bits.iter().copied().map(f16_bits_to_f32).collect();
        let mut transposed = vec![0_f32; weight.len()];
        for row in 0..rows {
            for col in 0..cols {
                transposed[col * rows + row] = weight[row * cols + col];
            }
        }
        let x: Vec<f32> = (0..2 * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.6)
            .collect();
        let y: Vec<f32> = (0..2 * rows)
            .map(|i| ((i as f32) * 0.023).cos() * 0.4)
            .collect();
        let expected_f = reference(&weight, rows, cols, &x, 2, false);
        let expected_r = reference(&weight, rows, cols, &y, 2, true);
        let q8f = quantize_f32_to_ggml_tensor_data(
            GgufWriteTensorType::Q8_0,
            &[cols as u64, rows as u64],
            &weight,
        )
        .unwrap();
        let q8r = quantize_f32_to_ggml_tensor_data(
            GgufWriteTensorType::Q8_0,
            &[rows as u64, cols as u64],
            &transposed,
        )
        .unwrap();
        let q4f = quantize_f32_to_ggml_tensor_data(
            GgufWriteTensorType::Q4_K,
            &[cols as u64, rows as u64],
            &weight,
        )
        .unwrap();
        let q4r = quantize_f32_to_ggml_tensor_data(
            GgufWriteTensorType::Q4_K,
            &[rows as u64, cols as u64],
            &transposed,
        )
        .unwrap();
        // Diagnostic reference only: inference consumes the packed operands directly.
        let r8f = reference(
            &decoded(&q8f, GGML_TYPE_Q8_0, cols),
            rows,
            cols,
            &x,
            2,
            false,
        );
        let r8r = reference(
            &decoded(&q8r, GGML_TYPE_Q8_0, rows),
            cols,
            rows,
            &y,
            2,
            false,
        );
        let r4f = reference(
            &decoded(&q4f, GGML_TYPE_Q4_K, cols),
            rows,
            cols,
            &x,
            2,
            false,
        );
        let r4r = reference(
            &decoded(&q4r, GGML_TYPE_Q4_K, rows),
            cols,
            rows,
            &y,
            2,
            false,
        );
        let mut config = GgmlCpuGraphConfig::conservative_default();
        config.backend = backend;
        let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
        assert_eq!(runner.backend_kind(), backend);
        let mut graph = runner.start_graph();
        let xf = graph.new_tensor_2d_f32(cols, 2, "x").unwrap();
        let xr = graph.new_tensor_2d_f32(rows, 2, "y").unwrap();
        let fp = graph
            .new_tensor_2d_f16(cols, rows, "f16_projection")
            .unwrap();
        let w8f = graph
            .new_matmul_weight_2d_typed(cols, rows, GGML_TYPE_Q8_0, "q8_forward")
            .unwrap();
        let w8r = graph
            .new_matmul_weight_2d_typed(rows, cols, GGML_TYPE_Q8_0, "q8_reverse")
            .unwrap();
        let w4f = graph
            .new_matmul_weight_2d_typed(cols, rows, GGML_TYPE_Q4_K, "q4_forward")
            .unwrap();
        let w4r = graph
            .new_matmul_weight_2d_typed(rows, cols, GGML_TYPE_Q4_K, "q4_reverse")
            .unwrap();
        for t in [xf, xr, fp, w8f, w8r, w4f, w4r] {
            graph.set_input(t).unwrap();
        }
        let shared = StackProjection::SharedFloat(fp);
        let pair8 = StackProjection::NativePair {
            forward: w8f,
            reverse: w8r,
        };
        let pair4 = StackProjection::NativePair {
            forward: w4f,
            reverse: w4r,
        };
        let outputs = [
            projection_forward(&graph, shared, xf).unwrap(),
            projection_reverse(&graph, shared, xr).unwrap(),
            projection_forward(&graph, pair8, xf).unwrap(),
            projection_reverse(&graph, pair8, xr).unwrap(),
            projection_forward(&graph, pair4, xf).unwrap(),
            projection_reverse(&graph, pair4, xr).unwrap(),
        ];
        for t in outputs {
            graph.set_output(t).unwrap();
        }
        graph.set_f32_slice(xf, &x, "x").unwrap();
        graph.set_f32_slice(xr, &y, "y").unwrap();
        graph.set_f16_bits_slice(fp, &bits, "f16").unwrap();
        for (t, b) in [(w8f, &q8f), (w8r, &q8r), (w4f, &q4f), (w4r, &q4r)] {
            graph.set_bytes_slice(t, b, "quant").unwrap();
        }
        let result = graph
            .compute_outputs_f32(&[
                (outputs[0], rows * 2),
                (outputs[1], cols * 2),
                (outputs[2], rows * 2),
                (outputs[3], cols * 2),
                (outputs[4], rows * 2),
                (outputs[5], cols * 2),
            ])
            .unwrap();
        let err = [
            max_error(&result[0], &expected_f),
            max_error(&result[1], &expected_r),
            max_error(&result[2], &expected_f),
            max_error(&result[3], &expected_r),
            max_error(&result[4], &expected_f),
            max_error(&result[5], &expected_r),
        ];
        let relative = [
            relative_rms(&result[2], &expected_f),
            relative_rms(&result[3], &expected_r),
            relative_rms(&result[4], &expected_f),
            relative_rms(&result[5], &expected_r),
        ];
        let decoded_errors = [
            max_error(&result[2], &r8f),
            max_error(&result[3], &r8r),
            max_error(&result[4], &r4f),
            max_error(&result[5], &r4r),
        ];
        let scale = (cols as f32).sqrt().recip() / 0.3;
        eprintln!(
            "projection backend={backend:?} stack={stack} shape={rows}x{cols} max_abs_f16=[{},{}] max_abs_q8=[{},{}] max_abs_q4=[{},{}] scaled_q8=[{},{}] scaled_q4=[{},{}] relative_rms_q8=[{},{}] relative_rms_q4=[{},{}] vs_decoded_max={decoded_errors:?} bytes_f16={} bytes_q8_pair={} bytes_q4_pair={}",
            err[0],
            err[1],
            err[2],
            err[3],
            err[4],
            err[5],
            err[2] * scale,
            err[3] * scale,
            err[4] * scale,
            err[5] * scale,
            relative[0],
            relative[1],
            relative[2],
            relative[3],
            bits.len() * 2,
            q8f.len() + q8r.len(),
            q4f.len() + q4r.len()
        );
        assert!(err[0] < 0.001 && err[1] < 0.001, "F16 directions: {err:?}");
        assert!(
            relative.iter().all(|&value| value < 0.2),
            "native versus original relative RMS {relative:?}"
        );
        for (error, expected) in decoded_errors.iter().zip([&r8f, &r8r, &r4f, &r4r]) {
            let peak = expected.iter().map(|v| v.abs()).fold(0_f32, f32::max);
            assert!(
                *error < 0.05 * peak + 0.002,
                "native vs decoded max {error}, peak {peak}"
            );
        }
    }
}
