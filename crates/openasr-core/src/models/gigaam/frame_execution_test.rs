//! Artifact-backed comparison using the official encoder and tokenizers.
use super::decode::DualHeads;
use super::frame_execution::*;
use super::head_weights::{HeadWeightBuilder, HeadWeights, MatrixType};
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
use serde_json::Value;
use std::{
    cell::RefCell,
    path::{Path, PathBuf},
    process::Command,
};

fn fixture(builder: &mut HeadWeightBuilder, dir: &Path, prefix: &str, kind: &str, classes: usize) {
    let matrix = |name: &str, width, rows| (name.to_owned(), width, rows);
    let matrices = if kind == "ctc" {
        vec![matrix("decoder_layers.0.weight", 768, classes)]
    } else {
        vec![
            matrix("decoder.embed.weight", 320, classes),
            matrix("decoder.lstm.weight_ih_l0", 320, 1280),
            matrix("decoder.lstm.weight_hh_l0", 320, 1280),
            matrix("joint.enc.weight", 768, 320),
            matrix("joint.pred.weight", 320, 320),
            matrix("joint.joint_net.1.weight", 320, classes),
        ]
    };
    for (name, width, rows) in matrices {
        builder
            .matrix(
                &format!("{prefix}{name}"),
                width,
                rows,
                MatrixType::F32,
                std::fs::read(dir.join(&name)).unwrap(),
            )
            .unwrap();
    }
    let vectors = if kind == "ctc" {
        vec![("decoder_layers.0.bias", classes)]
    } else {
        vec![
            ("decoder.lstm.bias_ih_l0", 1280),
            ("decoder.lstm.bias_hh_l0", 1280),
            ("joint.enc.bias", 320),
            ("joint.pred.bias", 320),
            ("joint.joint_net.1.bias", classes),
        ]
    };
    for (name, width) in vectors {
        builder
            .vector(
                &format!("{prefix}{name}"),
                width,
                std::fs::read(dir.join(name)).unwrap(),
            )
            .unwrap();
    }
}
fn make_rnnt<'a>(
    owner: &'a HeadWeights,
    runner: &'a RefCell<GgmlCpuGraphRunner>,
    prefix: &str,
    tokenizer: (PathBuf, String, String),
) -> RnntFrameHead<'a, (PathBuf, String, String)> {
    RnntFrameHead::new(
        RnntBinding::new(owner, runner, prefix, 768, 320, 320, 1025).unwrap(),
        tokenizer,
        1024,
    )
    .unwrap()
}
pub(super) fn decode_text(
    tokenizer: &(PathBuf, String, String),
    tokens: &[u32],
) -> Result<String, String> {
    let (base, kind, head) = tokenizer;
    let script = r#"import json,sys
from pathlib import Path
base,kind,head,ids=sys.argv[1:]
ids=json.loads(ids)
if kind=='ctc':
 cfg=json.loads((Path(base)/kind/'config.json').read_text())
 vocab=cfg['cfg']['decodings'][head]['vocabulary']
 print(''.join(vocab[i] for i in ids),end='')
else:
 import sentencepiece as sp
 model=sp.SentencePieceProcessor(model_file=str(Path(base)/kind/(head+'_tokenizer.model')))
 print(model.decode(ids),end='')
"#;
    let python = std::env::var("GIGAAM_PYTHON").map_err(|e| e.to_string())?;
    let out = Command::new(python)
        .arg("-c")
        .arg(script)
        .arg(base)
        .arg(kind)
        .arg(head)
        .arg(serde_json::to_string(tokens).map_err(|e| e.to_string())?)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into());
    }
    String::from_utf8(out.stdout).map_err(|e| e.to_string())
}
pub(super) fn expected(v: &Value, head: &str, key: &str) -> Vec<usize> {
    v[head][key]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap() as usize)
        .collect()
}
pub(super) fn frames(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len() % (768 * 4), 0);
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
#[test]
#[ignore = "requires locally generated official encoder frames and head weights"]
fn real_encoder_frames_dual_heads_match_official_tokens_frames_and_text() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let reference =
        PathBuf::from(std::env::var_os("GIGAAM_FRAME_REFERENCE").expect("GIGAAM_FRAME_REFERENCE"));
    let weights =
        PathBuf::from(std::env::var_os("GIGAAM_HEAD_PARITY_DIR").expect("GIGAAM_HEAD_PARITY_DIR"));
    let baseline = PathBuf::from(std::env::var_os("GIGAAM_BASELINE").expect("GIGAAM_BASELINE"));
    let tokenizer = |kind: &str, head: &str| (baseline.clone(), kind.to_owned(), head.to_owned());
    for kind in ["ctc", "rnnt"] {
        let refs: Value = serde_json::from_slice(
            &std::fs::read(reference.join(format!("{kind}-reference.json"))).unwrap(),
        )
        .unwrap();
        let mut builder = HeadWeightBuilder::new(&runner).unwrap();
        let raw = weights.join(format!("{kind}-raw-f32"));
        let e2e = weights.join(format!("{kind}-e2e-f32"));
        let all = frames(&reference.join(format!("{kind}-frames.f32")));
        fixture(
            &mut builder,
            &raw,
            "raw.",
            kind,
            if kind == "ctc" { 61 } else { 1025 },
        );
        fixture(
            &mut builder,
            &e2e,
            "e2e.",
            kind,
            if kind == "ctc" { 146 } else { 1025 },
        );
        let owner = builder.finish().unwrap();
        if kind == "ctc" {
            let mut heads = DualHeads {
                raw: CtcFrameHead::new(
                    &owner,
                    &runner,
                    "raw.",
                    768,
                    61,
                    tokenizer(kind, "raw"),
                    60,
                )
                .unwrap(),
                e2e: CtcFrameHead::new(
                    &owner,
                    &runner,
                    "e2e.",
                    768,
                    146,
                    tokenizer(kind, "e2e"),
                    145,
                )
                .unwrap(),
            };
            for frame in all.chunks_exact(768) {
                heads = append_ctc_dual_frame(heads, frame).unwrap();
            }
            for (name, head) in [("raw", heads.raw), ("e2e", heads.e2e)] {
                let got = head.decoder.finish(decode_text).unwrap();
                assert_eq!(
                    got.token_ids
                        .iter()
                        .map(|&v| v as usize)
                        .collect::<Vec<_>>(),
                    expected(&refs, name, "tokens")
                );
                assert_eq!(
                    got.token_spans
                        .iter()
                        .map(|s| s.start_frame)
                        .collect::<Vec<_>>(),
                    expected(&refs, name, "frames")
                );
                assert_eq!(got.text, refs[name]["text"].as_str().unwrap());
                eprintln!(
                    "{kind} {name} frames={} tokens={} text={:?}",
                    got.frame_count,
                    got.token_ids.len(),
                    got.text
                );
            }
        } else {
            let mut heads = DualHeads {
                raw: make_rnnt(&owner, &runner, "raw.", tokenizer(kind, "raw")),
                e2e: make_rnnt(&owner, &runner, "e2e.", tokenizer(kind, "e2e")),
            };
            for frame in all.chunks_exact(768) {
                heads = append_rnnt_dual_frame(heads, frame).unwrap();
            }
            for (name, head) in [("raw", heads.raw), ("e2e", heads.e2e)] {
                let (text, ids, positions) = head.decoder.finish(decode_text).unwrap();
                assert_eq!(
                    ids.iter().map(|&v| v as usize).collect::<Vec<_>>(),
                    expected(&refs, name, "tokens")
                );
                assert_eq!(positions, expected(&refs, name, "frames"));
                assert_eq!(text, refs[name]["text"].as_str().unwrap());
                eprintln!(
                    "{kind} {name} frames={} tokens={} text={text:?}",
                    all.len() / 768,
                    ids.len()
                );
            }
        }
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn synthetic(
    builder: &mut HeadWeightBuilder,
    prefix: &str,
    blank_wins: bool,
    embedding_width: usize,
    embedding_rows: usize,
    embedding_type: MatrixType,
) {
    builder
        .matrix(
            &format!("{prefix}decoder.embed.weight"),
            embedding_width,
            embedding_rows,
            embedding_type,
            vec![
                0;
                embedding_width
                    * embedding_rows
                    * if embedding_type == MatrixType::F32 {
                        4
                    } else {
                        2
                    }
            ],
        )
        .unwrap();
    let mut matrix = |name: &str, width, rows, values: &[f32]| {
        builder
            .matrix(
                &format!("{prefix}{name}"),
                width,
                rows,
                MatrixType::F32,
                bytes(values),
            )
            .unwrap()
    };
    matrix("decoder.lstm.weight_ih_l0", 1, 4, &[0.; 4]);
    matrix("decoder.lstm.weight_hh_l0", 1, 4, &[0.; 4]);
    matrix("joint.enc.weight", 1, 1, &[0.]);
    matrix("joint.pred.weight", 1, 1, &[0.]);
    matrix("joint.joint_net.1.weight", 1, 2, &[0.; 2]);
    for (name, values) in [
        ("decoder.lstm.bias_ih_l0", &[0., 0., 1., 0.][..]),
        ("decoder.lstm.bias_hh_l0", &[0., 0., 0., 0.]),
        ("joint.enc.bias", &[0.]),
        ("joint.pred.bias", &[0.]),
        (
            "joint.joint_net.1.bias",
            if blank_wins { &[0., 1.] } else { &[1., 0.] },
        ),
    ] {
        builder
            .vector(&format!("{prefix}{name}"), values.len(), bytes(values))
            .unwrap();
    }
}
#[test]
fn encoder_arena_and_head_share_one_runner_and_release_on_drop() {
    use crate::device::execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
    };
    use crate::device::execution_policy::DefaultExecutionPolicyResolver;
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    use std::sync::Arc;
    let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
        maximum_owned_basis_points: 10_000,
        minimum_headroom_bytes: 0,
    }));
    let services = NativeExecutionServices::new_with_broker(
        Arc::new(DefaultExecutionPolicyResolver),
        Arc::clone(&broker),
    )
    .unwrap();
    let _guard = install_native_execution_services(&services);
    let runner = RefCell::new(
        GgmlCpuGraphRunner::new_bounded_cpu(GgmlCpuGraphConfig::conservative_default()).unwrap(),
    );
    let mut encoder_arena = runner
        .borrow()
        .start_static_tensor_arena(1024 * 1024)
        .unwrap();
    let weight = encoder_arena
        .new_tensor_2d_f16(2, 2, "encoder weight")
        .unwrap();
    encoder_arena
        .set_f16_bits_slice(weight, &[0x3c00, 0, 0, 0x3c00], "encoder weight")
        .unwrap();
    let mut builder = HeadWeightBuilder::new(&runner).unwrap();
    builder
        .matrix(
            "raw.decoder_layers.0.weight",
            1,
            2,
            MatrixType::F32,
            vec![0; 8],
        )
        .unwrap();
    builder
        .vector("raw.decoder_layers.0.bias", 2, vec![0; 8])
        .unwrap();
    let head_weights = builder.finish().unwrap();
    {
        let mut runner = runner.borrow_mut();
        let mut graph = runner.try_start_graph().unwrap();
        let input = graph.new_tensor_2d_f32(2, 1, "input").unwrap();
        let output = graph
            .mul_mat(encoder_arena.graph_tensor(weight), input)
            .unwrap();
        graph.set_input(input).unwrap();
        graph.set_output(output).unwrap();
        graph.set_f32_slice(input, &[2.0, 3.0], "input").unwrap();
        assert_eq!(graph.compute_output_f32(output, 2).unwrap(), vec![2.0, 3.0]);
    }
    {
        let mut head = CtcFrameHead::new(&head_weights, &runner, "raw.", 1, 2, (), 1).unwrap();
        head.append_frame(&[0.0]).unwrap();
    }
    assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes > 0);
    drop(encoder_arena);
    drop(head_weights);
    drop(runner);
    assert_eq!(
        broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
        0
    );
}

#[test]
fn frame_heads_reject_weights_from_a_different_live_runner() {
    let first = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let second = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let mut ctc = HeadWeightBuilder::new(&first).unwrap();
    ctc.matrix(
        "raw.decoder_layers.0.weight",
        1,
        2,
        MatrixType::F32,
        vec![0; 8],
    )
    .unwrap();
    ctc.vector("raw.decoder_layers.0.bias", 2, vec![0; 8])
        .unwrap();
    let ctc = ctc.finish().unwrap();
    assert!(CtcFrameHead::new(&ctc, &second, "raw.", 1, 2, (), 1).is_err());
    assert!(CtcFrameHead::new(&ctc, &first, "raw.", 1, 2, (), 1).is_ok());
    let mut rnnt = HeadWeightBuilder::new(&first).unwrap();
    synthetic(&mut rnnt, "raw.", false, 1, 2, MatrixType::F32);
    let rnnt = rnnt.finish().unwrap();
    assert!(RnntBinding::new(&rnnt, &second, "raw.", 1, 1, 1, 2).is_err());
    assert!(RnntBinding::new(&rnnt, &first, "raw.", 1, 1, 1, 2).is_ok());
}

#[test]
fn actual_second_ctc_head_failure_discards_frame_state() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let owner = |width: usize| {
        let mut builder = HeadWeightBuilder::new(&runner).unwrap();
        builder
            .matrix(
                "raw.decoder_layers.0.weight",
                width,
                2,
                MatrixType::F32,
                vec![0; width * 2 * 4],
            )
            .unwrap();
        builder
            .vector("raw.decoder_layers.0.bias", 2, vec![0; 8])
            .unwrap();
        builder.finish().unwrap()
    };
    let first = owner(1);
    let second = owner(2);
    let heads = DualHeads {
        raw: CtcFrameHead::new(&first, &runner, "raw.", 1, 2, (), 1).unwrap(),
        e2e: CtcFrameHead::new(&second, &runner, "raw.", 2, 2, (), 1).unwrap(),
    };
    assert!(append_ctc_dual_frame(heads, &[0.]).is_err());
    // Weight owners remain independently usable; the consumed frame state
    // cannot be retried after one head has advanced.
    assert!(runner.try_borrow_mut().is_ok());
}

#[test]
fn actual_graph_frame_limit_and_dual_head_state_are_independent() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let mut builder = HeadWeightBuilder::new(&runner).unwrap();
    synthetic(&mut builder, "raw.", false, 1, 2, MatrixType::F32);
    let owner = builder.finish().unwrap();
    let mut other_builder = HeadWeightBuilder::new(&runner).unwrap();
    synthetic(&mut other_builder, "raw.", true, 1, 2, MatrixType::F32);
    let other_owner = other_builder.finish().unwrap();
    {
        let mut heads = DualHeads {
            raw: RnntFrameHead::new(
                RnntBinding::new(&owner, &runner, "raw.", 1, 1, 1, 2).unwrap(),
                "raw",
                1,
            )
            .unwrap(),
            e2e: RnntFrameHead::new(
                RnntBinding::new(&other_owner, &runner, "raw.", 1, 1, 1, 2).unwrap(),
                "e2e",
                1,
            )
            .unwrap(),
        };
        heads = append_rnnt_dual_frame(heads, &[0.]).unwrap();
        heads = append_rnnt_dual_frame(heads, &[0.]).unwrap();
        let (_, raw, raw_frames) = heads.raw.decoder.finish(|_, _| Ok(String::new())).unwrap();
        let (_, e2e, e2e_frames) = heads.e2e.decoder.finish(|_, _| Ok(String::new())).unwrap();
        assert_eq!(raw, vec![0; 20]);
        assert_eq!(raw_frames, [vec![0; 10], vec![1; 10]].concat());
        assert!(e2e.is_empty());
        assert!(e2e_frames.is_empty());
    }
}

#[test]
fn offline_joiner_batches_match_framewise_and_discard_the_stale_suffix() {
    let runner =
        RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap());
    let mut builder = HeadWeightBuilder::new(&runner).unwrap();
    synthetic(&mut builder, "raw.", false, 1, 2, MatrixType::F32);
    // Initial prediction lets a unit frame emit. After the first emission,
    // its embedding drives the predictor high enough to blank both that
    // same frame and the remaining unit frames in the speculative batch.
    for (name, rows, values) in [
        ("decoder.embed.weight", 2, &[1., 0.][..]),
        ("decoder.lstm.weight_ih_l0", 4, &[0., 0., 8., 0.]),
        ("decoder.lstm.weight_hh_l0", 4, &[0.; 4]),
        ("joint.enc.weight", 1, &[1.]),
        ("joint.pred.weight", 1, &[-4.]),
        ("joint.joint_net.1.weight", 2, &[1., 0.]),
    ] {
        builder
            .matrix(
                &format!("e2e.{name}"),
                1,
                rows,
                MatrixType::F32,
                bytes(values),
            )
            .unwrap();
    }
    for (name, values) in [
        ("decoder.lstm.bias_ih_l0", &[0.; 4][..]),
        ("decoder.lstm.bias_hh_l0", &[0.; 4]),
        ("joint.enc.bias", &[0.]),
        ("joint.pred.bias", &[0.]),
        ("joint.joint_net.1.bias", &[0., 0.5]),
    ] {
        builder
            .vector(&format!("e2e.{name}"), values.len(), bytes(values))
            .unwrap();
    }
    let owner = builder.finish().unwrap();
    let heads = || {
        let bind = |prefix| {
            RnntFrameHead::new(
                RnntBinding::new(&owner, &runner, prefix, 1, 1, 1, 2).unwrap(),
                (),
                1,
            )
            .unwrap()
        };
        DualHeads {
            raw: bind("raw."),
            e2e: bind("e2e."),
        }
    };
    let mut frames = [0.; 27];
    frames[22..25].fill(1.);
    let baseline = append_rnnt_dual_batch(heads(), &frames, 1).unwrap();
    let batched = append_rnnt_offline_batch(heads(), &frames, 1).unwrap();
    assert_eq!(batched.raw.decoder.emissions().frame_count, frames.len());
    assert_eq!(batched.e2e.decoder.emissions().frame_count, frames.len());
    let emissions =
        |head: RnntFrameHead<'_, ()>| head.decoder.finish(|_, _| Ok(String::new())).unwrap();
    let raw = emissions(batched.raw);
    assert_eq!(raw.1.len(), 10 * frames.len());
    assert_eq!(raw.2.last(), Some(&26));
    assert_eq!(raw, emissions(baseline.raw));
    let e2e = emissions(batched.e2e);
    assert_eq!((&e2e.1[..], &e2e.2[..]), (&[0][..], &[22][..]));
    assert_eq!(e2e, emissions(baseline.e2e));

    assert!(append_rnnt_offline_batch(heads(), &[f32::NAN], 1).is_err());
    let mut second_head_fails = heads();
    second_head_fails.e2e.decoder.previous = Some(1); // invalid blank embedding
    assert!(matches!(
        append_rnnt_offline_batch(second_head_fails, &frames, 1),
        Err(error) if error.contains("token out of range")
    ));
    {
        let canceled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _cancel = crate::ggml_runtime::InheritedJobCancelGuard::arm(&canceled);
        crate::ggml_runtime::cancel_after_native_polls_for_test(4);
        assert!(append_rnnt_offline_batch(heads(), &frames, 1).is_err());
        assert!(canceled.load(std::sync::atomic::Ordering::Acquire));
    }
    let recovered = append_rnnt_offline_batch(heads(), &frames, 1).unwrap();
    assert_eq!(emissions(recovered.raw), raw);
    assert_eq!(emissions(recovered.e2e), e2e);
}

#[test]
fn embedding_shape_and_previous_token_fail_closed() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    for (width, rows) in [(1, 1), (2, 2), (1, 3)] {
        let mut builder = HeadWeightBuilder::new(&runner).unwrap();
        synthetic(&mut builder, "head.", false, width, rows, MatrixType::F32);
        let owner = builder.finish().unwrap();
        assert!(
            RnntBinding::new(&owner, &runner, "head.", 1, 1, 1, 2).is_err(),
            "embedding {width}x{rows}"
        );
    }
    let mut builder = HeadWeightBuilder::new(&runner).unwrap();
    synthetic(&mut builder, "head.", false, 1, 2, MatrixType::F32);
    let owner = builder.finish().unwrap();
    let mut head = RnntFrameHead::new(
        RnntBinding::new(&owner, &runner, "head.", 1, 1, 1, 2).unwrap(),
        (),
        1,
    )
    .unwrap();
    head.decoder.previous = Some(1); // blank is not a valid predictor label.
    assert!(
        head.append_frame(&[0.])
            .unwrap_err()
            .contains("token out of range")
    );
    head.decoder.previous = Some(u32::MAX);
    assert!(
        head.append_frame(&[0.])
            .unwrap_err()
            .contains("token out of range")
    );
    head.decoder.previous = None;
    assert!(head.append_frame(&[0., 0.]).is_err());
    assert!(head.append_frame(&[f32::NAN]).is_err());
}

#[test]
fn builder_rejects_bad_payload_types_duplicates_and_shapes() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let mut b = HeadWeightBuilder::new(&runner).unwrap();
    assert!(b.matrix("bad", 2, 2, MatrixType::F16, vec![0; 16]).is_err());
    assert!(b.vector("bad", 2, vec![0; 4]).is_err());
    assert!(
        b.matrix("overflow", usize::MAX, 2, MatrixType::F32, vec![])
            .is_err()
    );
    assert!(b.matrix("empty", 0, 2, MatrixType::F32, vec![]).is_err());
    b.matrix("half", 2, 2, MatrixType::F16, vec![0; 8]).unwrap();
    assert!(b.vector("half", 2, vec![0; 8]).is_err());
    b.matrix(
        "ctc.decoder_layers.0.bias",
        2,
        1,
        MatrixType::F32,
        vec![0; 8],
    )
    .unwrap();
    b.matrix(
        "ctc.decoder_layers.0.weight",
        1,
        2,
        MatrixType::F32,
        vec![0; 8],
    )
    .unwrap();
    let owner = b.finish().unwrap();
    assert!(CtcFrameHead::new(&owner, &runner, "ctc.", 1, 2, (), 1).is_err());
    assert!(CtcFrameHead::new(&owner, &runner, "missing.", 1, 2, (), 1).is_err());
}

#[test]
fn head_source_owner_fixed_leases_refund_after_owner_drop() {
    use crate::device::execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
    };
    use crate::device::execution_policy::DefaultExecutionPolicyResolver;
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    use std::sync::Arc;
    let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
        maximum_owned_basis_points: 10_000,
        minimum_headroom_bytes: 0,
    }));
    let services = NativeExecutionServices::new_with_broker(
        Arc::new(DefaultExecutionPolicyResolver),
        broker.clone(),
    )
    .unwrap();
    let _guard = install_native_execution_services(&services);
    let runner =
        RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap());
    let mut builder = HeadWeightBuilder::new(&runner).unwrap();
    builder
        .matrix_descriptor("first", 1, 1, MatrixType::F32)
        .unwrap();
    builder.vector_descriptor("second", 1).unwrap();
    let owner = builder
        .finish_from_source(|_, arena, tensor| {
            arena
                .set_bytes_slice(tensor, &0f32.to_le_bytes(), "test weight")
                .map_err(|e| e.to_string())
        })
        .unwrap();
    assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes > 0);
    let mut weight = crate::models::system_memory_owner::NestedHostCacheWeight::default();
    owner.add_host_cache_weight(&mut weight).unwrap();
    runner
        .borrow()
        .add_cpu_graph_cache_weight(&mut weight)
        .unwrap();
    assert_eq!(
        weight.bytes(),
        broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes
    );
    assert!(weight.bytes() >= owner.entry_capacity_bytes().unwrap());
    drop(owner);
    drop(runner);
    assert_eq!(
        broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
        0
    );
}

#[test]
fn head_descriptor_build_rejects_uninitialized_or_partial_uploads() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let mut staged = HeadWeightBuilder::new(&runner).unwrap();
    staged
        .matrix_descriptor("first", 1, 1, MatrixType::F32)
        .unwrap();
    assert!(staged.finish().is_err());

    let mut streamed = HeadWeightBuilder::new(&runner).unwrap();
    streamed
        .matrix_descriptor("first", 1, 1, MatrixType::F32)
        .unwrap();
    streamed.vector_descriptor("second", 1).unwrap();
    let mut calls = 0;
    let result = streamed.finish_from_source(|_, arena, tensor| {
        calls += 1;
        if calls == 2 {
            return Err("second upload failed".into());
        }
        arena
            .set_bytes_slice(tensor, &0f32.to_le_bytes(), "test weight")
            .map_err(|e| e.to_string())
    });
    assert!(result.is_err());
    assert_eq!(calls, 2);

    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&cancel);
    let mut streamed = HeadWeightBuilder::new(&runner).unwrap();
    streamed
        .matrix_descriptor("first", 1, 1, MatrixType::F32)
        .unwrap();
    streamed.vector_descriptor("second", 1).unwrap();
    let mut calls = 0;
    let result = streamed.finish_from_source(|_, arena, tensor| {
        calls += 1;
        arena
            .set_bytes_slice(tensor, &0f32.to_le_bytes(), "test weight")
            .map_err(|e| e.to_string())?;
        cancel.store(true, Ordering::SeqCst);
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(calls, 1);
}

#[test]
fn f16_embedding_accepts_highest_nonblank_token() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let mut builder = HeadWeightBuilder::new(&runner).unwrap();
    synthetic(&mut builder, "head.", false, 1, 2, MatrixType::F16);
    let owner = builder.finish().unwrap();
    let mut head = RnntFrameHead::new(
        RnntBinding::new(&owner, &runner, "head.", 1, 1, 1, 2).unwrap(),
        (),
        1,
    )
    .unwrap();
    head.decoder.previous = Some(0);
    head.append_frame(&[0.]).unwrap();
    assert_eq!(head.decoder.emissions().closed, vec![0; 10]);
}

#[test]
fn busy_runner_is_error_without_advancing_head() {
    let runner = RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap());
    let mut builder = HeadWeightBuilder::new(&runner).unwrap();
    synthetic(&mut builder, "head.", false, 1, 2, MatrixType::F32);
    let owner = builder.finish().unwrap();
    let binding = RnntBinding::new(&owner, &runner, "head.", 1, 1, 1, 2).unwrap();
    let mut head = RnntFrameHead::new(binding, (), 1).unwrap();
    let held_runner = runner.borrow_mut();
    assert!(
        head.append_frame(&[0.])
            .unwrap_err()
            .contains("already in use")
    );
    assert!(head.decoder.emissions().closed.is_empty());
    drop(held_runner);
    head.append_frame(&[0.]).unwrap();
    assert_eq!(head.decoder.emissions().closed.len(), 10);
}
