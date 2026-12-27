//! Optional artifact-backed comparison against the upstream PyTorch heads.
//! The fixture directory is external: no model weights are checked in.
use super::*;
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
use std::path::Path;

type Input<'a> = (Tensor<'a>, Vec<u8>);

fn read(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn vector<'a>(g: &Graph<'a>, dir: &Path, name: &str, inputs: &mut Vec<Input<'a>>) -> Tensor<'a> {
    let data = read(dir, name);
    let t = g
        .new_tensor_1d_f32(data.len() / 4, "parity vector")
        .unwrap();
    inputs.push((t, data));
    t
}
fn matrix<'a>(
    g: &Graph<'a>,
    dir: &Path,
    name: &str,
    width: usize,
    rows: usize,
    f16: bool,
    inputs: &mut Vec<Input<'a>>,
) -> Tensor<'a> {
    let t = if f16 {
        g.new_tensor_2d_f16(width, rows, "parity matrix").unwrap()
    } else {
        g.new_tensor_2d_f32(width, rows, "parity matrix").unwrap()
    };
    let data = read(dir, &format!("{name}{}", if f16 { ".f16" } else { "" }));
    inputs.push((t, data));
    t
}
fn linear_weights<'a>(
    g: &Graph<'a>,
    dir: &Path,
    name: &str,
    width: usize,
    rows: usize,
    f16: bool,
    inputs: &mut Vec<Input<'a>>,
) -> Linear<'a> {
    Linear {
        weight: matrix(g, dir, &format!("{name}.weight"), width, rows, f16, inputs),
        bias: vector(g, dir, &format!("{name}.bias"), inputs),
    }
}
fn execute<'a>(
    g: &mut Graph<'a>,
    inputs: &[Input<'a>],
    outputs: &[(Tensor<'a>, usize)],
) -> Vec<Vec<f32>> {
    for (t, _) in inputs {
        g.set_input(*t).unwrap();
    }
    for (t, _) in outputs {
        g.set_output(*t).unwrap();
    }
    g.prepare_one_shot_outputs_for_upload(&outputs.iter().map(|p| p.0).collect::<Vec<_>>())
        .unwrap();
    for (t, bytes) in inputs {
        // `set_bytes_slice` works for both leaf types without host conversion.
        g.set_bytes_slice(*t, bytes, "parity input").unwrap();
    }
    g.compute_outputs_f32(outputs).unwrap()
}
fn compare(dir: &Path, name: &str, actual: &[f32], tolerance: f32) {
    let expected = floats(&read(dir, name));
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().chain(&expected).all(|v| v.is_finite()));
    let max = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!("{} {name}: max_abs={max:.8}", dir.display());
    assert!(
        max <= tolerance,
        "{} {name}: {max} > {tolerance}",
        dir.display()
    );
}

#[test]
#[ignore = "requires locally generated official-weight fixtures"]
fn upstream_real_heads_f32_and_converted_f16() {
    let root = std::env::var_os("GIGAAM_HEAD_PARITY_DIR")
        .expect("set GIGAAM_HEAD_PARITY_DIR to generated official fixtures");
    let root = Path::new(&root);
    for head in ["raw", "e2e"] {
        for precision in ["f32", "f16"] {
            let f16 = precision == "f16";
            let ctc_dir = root.join(format!("ctc-{head}-{precision}"));
            let rnnt_dir = root.join(format!("rnnt-{head}-{precision}"));
            for case in 0..2 {
                let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
                let mut g = runner.start_graph();
                let mut inputs = Vec::new();
                let x = vector(&g, &ctc_dir, &format!("x{case}"), &mut inputs);
                let classes = if head == "raw" { 61 } else { 146 };
                let projection = linear_weights(
                    &g,
                    &ctc_dir,
                    "decoder_layers.0",
                    768,
                    classes,
                    f16,
                    &mut inputs,
                );
                let output = ctc_logits(&g, x, &projection).unwrap();
                let result = execute(&mut g, &inputs, &[(output, classes)]);
                compare(&ctc_dir, &format!("y{case}"), &result[0], 0.0001);

                let mut g = runner.start_graph();
                let mut inputs = Vec::new();
                let x = vector(&g, &rnnt_dir, &format!("x{case}"), &mut inputs);
                let emb = if case == 0 {
                    vector(&g, &rnnt_dir, "emb0", &mut inputs)
                } else {
                    let table = matrix(
                        &g,
                        &rnnt_dir,
                        "decoder.embed.weight",
                        320,
                        1025,
                        false,
                        &mut inputs,
                    );
                    let token = g.new_tensor_1d_i32(1, "parity token").unwrap();
                    inputs.push((token, 17_i32.to_le_bytes().to_vec()));
                    predictor_embedding(&g, table, token).unwrap()
                };
                let h = vector(&g, &rnnt_dir, &format!("h0{case}"), &mut inputs);
                let c = vector(&g, &rnnt_dir, &format!("c0{case}"), &mut inputs);
                let pi = Linear {
                    weight: matrix(
                        &g,
                        &rnnt_dir,
                        "decoder.lstm.weight_ih_l0",
                        320,
                        1280,
                        f16,
                        &mut inputs,
                    ),
                    bias: vector(&g, &rnnt_dir, "decoder.lstm.bias_ih_l0", &mut inputs),
                };
                let ph = Linear {
                    weight: matrix(
                        &g,
                        &rnnt_dir,
                        "decoder.lstm.weight_hh_l0",
                        320,
                        1280,
                        f16,
                        &mut inputs,
                    ),
                    bias: vector(&g, &rnnt_dir, "decoder.lstm.bias_hh_l0", &mut inputs),
                };
                let (hn, cn) = predictor_step(
                    &g,
                    emb,
                    h,
                    c,
                    320,
                    &PredictorWeights {
                        input: pi,
                        recurrent: ph,
                    },
                )
                .unwrap();
                let jw = JointWeights {
                    encoder: linear_weights(&g, &rnnt_dir, "joint.enc", 768, 320, f16, &mut inputs),
                    predictor: linear_weights(
                        &g,
                        &rnnt_dir,
                        "joint.pred",
                        320,
                        320,
                        f16,
                        &mut inputs,
                    ),
                    output: linear_weights(
                        &g,
                        &rnnt_dir,
                        "joint.joint_net.1",
                        320,
                        1025,
                        f16,
                        &mut inputs,
                    ),
                };
                let enc = linear(&g, x, &jw.encoder).unwrap();
                let pred = linear(&g, hn, &jw.predictor).unwrap();
                let y = joint_logits(&g, x, hn, &jw).unwrap();
                let result = execute(
                    &mut g,
                    &inputs,
                    &[(hn, 320), (cn, 320), (enc, 320), (pred, 320), (y, 1025)],
                );
                for (i, name) in ["h", "c", "enc", "pred", "y"].iter().enumerate() {
                    compare(&rnnt_dir, &format!("{name}{case}"), &result[i], 0.0001);
                }
            }
        }
    }
}
