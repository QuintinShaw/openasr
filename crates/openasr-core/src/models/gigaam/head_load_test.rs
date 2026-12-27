use super::super::decode::DualHeads;
use super::super::frame_execution::{
    CtcFrameHead, RnntBinding, RnntFrameHead, append_ctc_dual_frame, append_rnnt_dual_frame,
};
use super::*;
use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgufWriteTensor, GgufWriteTensorType,
    load_runtime_source_metadata_and_tensor_index, write_gguf_file_v0,
};
use std::{collections::BTreeMap, path::Path};

fn runner() -> std::cell::RefCell<GgmlCpuGraphRunner> {
    std::cell::RefCell::new(GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap())
}
fn native_tensors(
    variant: HeadVariant,
    d: Dimensions,
    fixture: Option<&Path>,
) -> Vec<GgufWriteTensor> {
    let mut out = Vec::new();
    for (head, classes) in [("raw", d.raw_classes), ("e2e", d.e2e_classes)] {
        let mut rows: Vec<(&str, Vec<u64>, GgufWriteTensorType)> = Vec::new();
        match variant {
            HeadVariant::Ctc => {
                rows.push((
                    "decoder_layers.0.weight",
                    vec![1, d.encoder as u64, classes as u64],
                    GgufWriteTensorType::F32,
                ));
                rows.push((
                    "decoder_layers.0.bias",
                    vec![classes as u64],
                    GgufWriteTensorType::F32,
                ));
            }
            HeadVariant::Rnnt => {
                let h = d.hidden as u64;
                let j = d.joint as u64;
                let c = classes as u64;
                let e = d.encoder as u64;
                rows.extend([
                    ("decoder.embed.weight", vec![h, c], GgufWriteTensorType::F32),
                    (
                        "decoder.lstm.weight_ih_l0",
                        vec![h, h * 4],
                        GgufWriteTensorType::F32,
                    ),
                    (
                        "decoder.lstm.weight_hh_l0",
                        vec![h, h * 4],
                        GgufWriteTensorType::F32,
                    ),
                    (
                        "decoder.lstm.bias_ih_l0",
                        vec![h * 4],
                        GgufWriteTensorType::F32,
                    ),
                    (
                        "decoder.lstm.bias_hh_l0",
                        vec![h * 4],
                        GgufWriteTensorType::F32,
                    ),
                    ("joint.enc.weight", vec![e, j], GgufWriteTensorType::F32),
                    ("joint.enc.bias", vec![j], GgufWriteTensorType::F32),
                    ("joint.pred.weight", vec![h, j], GgufWriteTensorType::F32),
                    ("joint.pred.bias", vec![j], GgufWriteTensorType::F32),
                    (
                        "joint.joint_net.1.weight",
                        vec![j, c],
                        GgufWriteTensorType::F32,
                    ),
                    ("joint.joint_net.1.bias", vec![c], GgufWriteTensorType::F32),
                ]);
            }
        }
        for (suffix, dims, typ) in rows {
            let n = dims.iter().product::<u64>() as usize;
            let data = if let Some(root) = fixture {
                std::fs::read(
                    root.join(format!(
                        "{}-{head}-f32",
                        if matches!(variant, HeadVariant::Ctc) {
                            "ctc"
                        } else {
                            "rnnt"
                        }
                    ))
                    .join(suffix),
                )
                .unwrap()
            } else {
                let mut data = vec![0; n * 4];
                if (suffix == "decoder_layers.0.bias" || suffix == "joint.joint_net.1.bias")
                    && classes == 2
                {
                    let index = if head == "raw" { 0 } else { 1 };
                    data[index * 4..index * 4 + 4].copy_from_slice(&2f32.to_le_bytes());
                }
                data
            };
            out.push(GgufWriteTensor {
                name: compact_name(&format!("model.heads.{head}.{suffix}")).unwrap(),
                dims,
                tensor_type: typ,
                data,
            });
        }
    }
    out
}
#[cfg(test)]
fn open_fixture(tensors: &[GgufWriteTensor]) -> (tempfile::TempDir, GgufRuntimeSourcePreflight) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("heads.gguf");
    write_gguf_file_v0(&path, &BTreeMap::new(), tensors).unwrap();
    let source = load_runtime_source_metadata_and_tensor_index(&path).unwrap();
    (dir, source)
}
fn small(variant: HeadVariant) -> Dimensions {
    match variant {
        HeadVariant::Ctc => Dimensions {
            encoder: 2,
            hidden: 0,
            joint: 0,
            raw_classes: 2,
            e2e_classes: 2,
        },
        HeadVariant::Rnnt => Dimensions {
            encoder: 32,
            hidden: 32,
            joint: 32,
            raw_classes: 2,
            e2e_classes: 2,
        },
    }
}
#[test]
fn synthetic_ctc_and_rnnt_gguf_load_and_keep_heads_separate() {
    for variant in [HeadVariant::Ctc, HeadVariant::Rnnt] {
        let d = small(variant);
        let mut tensors = native_tensors(variant, d, None);
        if matches!(variant, HeadVariant::Ctc) {
            let m = &mut tensors[0];
            m.tensor_type = GgufWriteTensorType::F16;
            m.data = vec![0; m.data.len() / 2];
        }
        let (_dir, source) = open_fixture(&tensors);
        let runner = runner();
        let owner = load_preflight_heads(&source, variant, d, &runner).unwrap();
        match variant {
            HeadVariant::Ctc => {
                assert_eq!(
                    owner.matrix_type("raw.decoder_layers.0.weight"),
                    Some(MatrixType::F16)
                );
                assert_eq!(
                    owner.matrix_type("e2e.decoder_layers.0.weight"),
                    Some(MatrixType::F32)
                );
                let mut h = DualHeads {
                    raw: CtcFrameHead::new(&owner, &runner, "raw.", d.encoder, 2, (), 1).unwrap(),
                    e2e: CtcFrameHead::new(&owner, &runner, "e2e.", d.encoder, 2, (), 1).unwrap(),
                };
                h = append_ctc_dual_frame(h, &vec![0.; d.encoder]).unwrap();
                assert_eq!(
                    h.raw
                        .decoder
                        .finish(|_, _| Ok(String::new()))
                        .unwrap()
                        .token_ids,
                    [0]
                );
                assert!(
                    h.e2e
                        .decoder
                        .finish(|_, _| Ok(String::new()))
                        .unwrap()
                        .token_ids
                        .is_empty()
                );
            }
            HeadVariant::Rnnt => {
                let mut h = DualHeads {
                    raw: RnntFrameHead::new(
                        RnntBinding::new(&owner, &runner, "raw.", d.encoder, d.hidden, d.joint, 2)
                            .unwrap(),
                        (),
                        1,
                    )
                    .unwrap(),
                    e2e: RnntFrameHead::new(
                        RnntBinding::new(&owner, &runner, "e2e.", d.encoder, d.hidden, d.joint, 2)
                            .unwrap(),
                        (),
                        1,
                    )
                    .unwrap(),
                };
                h = append_rnnt_dual_frame(h, &vec![0.; d.encoder]).unwrap();
                assert_eq!(
                    h.raw.decoder.finish(|_, _| Ok(String::new())).unwrap().1,
                    vec![0; 10]
                );
                assert!(
                    h.e2e
                        .decoder
                        .finish(|_, _| Ok(String::new()))
                        .unwrap()
                        .1
                        .is_empty()
                );
            }
        }
    }
}
#[test]
fn rejects_nonfinite_head_matrices_and_biases() {
    let d = small(HeadVariant::Ctc);
    for index in [0, 1] {
        let mut tensors = native_tensors(HeadVariant::Ctc, d, None);
        tensors[index].data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let (_dir, source) = open_fixture(&tensors);
        assert!(load_preflight_heads(&source, HeadVariant::Ctc, d, &runner()).is_err());
    }
}

#[test]
fn rejects_missing_shapes_bias_type_and_quantized_embedding() {
    let d = small(HeadVariant::Ctc);
    let base = native_tensors(HeadVariant::Ctc, d, None);
    let (_dir, wrong_variant) = open_fixture(&base);
    assert!(
        load_preflight_heads(
            &wrong_variant,
            HeadVariant::Rnnt,
            small(HeadVariant::Rnnt),
            &runner()
        )
        .is_err()
    );
    let mut missing = base.clone();
    missing.pop();
    let (_dir, p) = open_fixture(&missing);
    assert!(load_preflight_heads(&p, HeadVariant::Ctc, d, &runner()).is_err());
    let mut bad = base.clone();
    bad[0].dims = vec![2, 2];
    let (_dir, p) = open_fixture(&bad);
    assert!(load_preflight_heads(&p, HeadVariant::Ctc, d, &runner()).is_err());
    let mut bad = base.clone();
    bad[1].tensor_type = GgufWriteTensorType::F16;
    bad[1].data = vec![0; 4];
    let (_dir, p) = open_fixture(&bad);
    assert!(load_preflight_heads(&p, HeadVariant::Ctc, d, &runner()).is_err());
    let d = small(HeadVariant::Rnnt);
    let mut bad = native_tensors(HeadVariant::Rnnt, d, None);
    bad[0].tensor_type = GgufWriteTensorType::Q8_0;
    bad[0].data = vec![0; 68];
    let (_dir, p) = open_fixture(&bad);
    assert!(load_preflight_heads(&p, HeadVariant::Rnnt, d, &runner()).is_err());
}

/// This is an actual GGUF preflight of converted official head tensors, not a
/// VerifiedPack: the file deliberately contains only heads, not a full model.
#[test]
#[ignore = "requires local official head and encoder fixtures"]
fn converted_real_heads_from_gguf_match_official_frame_decoding() {
    use super::super::frame_execution_test::{decode_text, expected, frames};
    use crate::device::execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
    };
    use crate::device::execution_policy::DefaultExecutionPolicyResolver;
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    use std::{path::PathBuf, sync::Arc};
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
    let fixture = PathBuf::from(std::env::var_os("GIGAAM_HEAD_PARITY_DIR").expect("head fixtures"));
    let reference =
        PathBuf::from(std::env::var_os("GIGAAM_FRAME_REFERENCE").expect("frame fixtures"));
    let baseline = PathBuf::from(std::env::var_os("GIGAAM_BASELINE").expect("baseline"));
    let tokenizer = |kind: &str, head: &str| (baseline.clone(), kind.to_owned(), head.to_owned());
    for (kind, variant) in [("ctc", HeadVariant::Ctc), ("rnnt", HeadVariant::Rnnt)] {
        let d = variant.dimensions();
        let tensors = native_tensors(variant, d, Some(&fixture));
        let (_dir, preflight) = open_fixture(&tensors);
        let runner = std::cell::RefCell::new(
            GgmlCpuGraphRunner::new_bounded_cpu(GgmlCpuGraphConfig::conservative_default())
                .unwrap(),
        );
        let owner = load_preflight_heads(&preflight, variant, d, &runner).unwrap();
        let all = frames(&reference.join(format!("{kind}-frames.f32")));
        let reference: serde_json::Value = serde_json::from_slice(
            &std::fs::read(reference.join(format!("{kind}-reference.json"))).unwrap(),
        )
        .unwrap();
        match variant {
            HeadVariant::Ctc => {
                let mut heads = DualHeads {
                    raw: CtcFrameHead::new(
                        &owner,
                        &runner,
                        "raw.",
                        d.encoder,
                        d.raw_classes,
                        tokenizer(kind, "raw"),
                        d.raw_classes - 1,
                    )
                    .unwrap(),
                    e2e: CtcFrameHead::new(
                        &owner,
                        &runner,
                        "e2e.",
                        d.encoder,
                        d.e2e_classes,
                        tokenizer(kind, "e2e"),
                        d.e2e_classes - 1,
                    )
                    .unwrap(),
                };
                for frame in all.chunks_exact(d.encoder) {
                    heads = append_ctc_dual_frame(heads, frame).unwrap();
                }
                for (name, head) in [("raw", heads.raw), ("e2e", heads.e2e)] {
                    let result = head.decoder.finish(decode_text).unwrap();
                    assert_eq!(
                        result
                            .token_ids
                            .iter()
                            .map(|&x| x as usize)
                            .collect::<Vec<_>>(),
                        expected(&reference, name, "tokens")
                    );
                    assert_eq!(
                        result
                            .token_spans
                            .iter()
                            .map(|x| x.start_frame)
                            .collect::<Vec<_>>(),
                        expected(&reference, name, "frames")
                    );
                    assert_eq!(result.text, reference[name]["text"].as_str().unwrap());
                    eprintln!(
                        "{kind} {name} {} frames {} tokens {:?}",
                        all.len() / d.encoder,
                        result.token_ids.len(),
                        result.text
                    );
                }
            }
            HeadVariant::Rnnt => {
                let mut heads = DualHeads {
                    raw: RnntFrameHead::new(
                        RnntBinding::new(
                            &owner,
                            &runner,
                            "raw.",
                            d.encoder,
                            d.hidden,
                            d.joint,
                            d.raw_classes,
                        )
                        .unwrap(),
                        tokenizer(kind, "raw"),
                        d.raw_classes - 1,
                    )
                    .unwrap(),
                    e2e: RnntFrameHead::new(
                        RnntBinding::new(
                            &owner,
                            &runner,
                            "e2e.",
                            d.encoder,
                            d.hidden,
                            d.joint,
                            d.e2e_classes,
                        )
                        .unwrap(),
                        tokenizer(kind, "e2e"),
                        d.e2e_classes - 1,
                    )
                    .unwrap(),
                };
                for frame in all.chunks_exact(d.encoder) {
                    heads = append_rnnt_dual_frame(heads, frame).unwrap();
                }
                for (name, head) in [("raw", heads.raw), ("e2e", heads.e2e)] {
                    let (text, ids, positions) = head.decoder.finish(decode_text).unwrap();
                    assert_eq!(
                        ids.iter().map(|&x| x as usize).collect::<Vec<_>>(),
                        expected(&reference, name, "tokens")
                    );
                    assert_eq!(positions, expected(&reference, name, "frames"));
                    assert_eq!(text, reference[name]["text"].as_str().unwrap());
                    eprintln!(
                        "{kind} {name} {} frames {} tokens {text:?}",
                        all.len() / d.encoder,
                        ids.len()
                    );
                }
            }
        }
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
        assert!(weight.bytes() > 0);
        drop(owner);
        drop(runner);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }
}
