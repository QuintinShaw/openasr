use std::collections::BTreeMap;
use std::ffi::OsString;

use crate::models::mapped_token_embedding::load_mapped_token_embedding_table_from_reader;
use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

use super::*;

#[test]
fn logits_executor_drops_reusable_session_before_runner() {
    let source = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/nn/causal_lm/logits.rs"),
    )
    .expect("read logits.rs");
    let struct_body = source
        .split("struct Qwen3AsrLlmLogitsHeadGraphExecutor {")
        .nth(1)
        .expect("executor struct")
        .split('}')
        .next()
        .expect("struct body");
    let reuse = struct_body
        .find("reuse: Option<QwenReusableLogitsGraph>")
        .expect("reuse field");
    let runner = struct_body
        .find("runner: GgmlCpuGraphRunner")
        .expect("runner field");
    assert!(
        reuse < runner,
        "logits persistent session must drop before the runner it aliases, got reuse@{reuse} runner@{runner}"
    );
}

#[test]
fn untied_session_head_borrows_the_output_matrix_not_the_embedding() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("output.gguf");
    let spec = TinyGgufFixtureSpec::new(BTreeMap::new())
        .with_tensor_shape("output.weight", [2_u64, 3_u64])
        .with_tensor_shape("output_norm.weight", [2_u64]);
    write_tiny_gguf_runtime_source(&path, &spec).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    let reader = GgufTensorDataReader::from_runtime_source(&source).unwrap();
    let cpu = GgmlCpuGraphBackend::Cpu;
    let head = load_llm_logits_head_from_reader_with_tensor_names(
        &reader,
        2,
        3,
        "output_norm.weight",
        "output.weight",
        DEFAULT_RMS_NORM_EPSILON,
        cpu,
    )
    .unwrap();
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let loaded = runner.load_gguf_weight_context(&source).unwrap();
    let mut shared = head.new_decoder_runtime(cpu, Some(&loaded), true).unwrap();
    let mut separate = head.new_decoder_runtime(cpu, Some(&loaded), false).unwrap();
    assert!(matches!(
        shared.executor.as_ref().unwrap().output_weight,
        LlmWeightHandle::Loaded(_)
    ));
    assert!(matches!(
        separate.executor.as_ref().unwrap().output_weight,
        LlmWeightHandle::Arena(_)
    ));
    drop(loaded);
    assert_eq!(
        shared
            .compute_logits_for_last_hidden(&head, &[1., 2.])
            .unwrap(),
        separate
            .compute_logits_for_last_hidden(&head, &[1., 2.])
            .unwrap()
    );
}

#[test]
fn tied_embedding_and_logits_share_one_mmap_payload_range() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("qwen-tied-embedding.gguf");
    let tied_weight_name = "token_embd.weight";
    let output_norm_name = "output_norm.weight";
    let spec = TinyGgufFixtureSpec::new(BTreeMap::new())
        .with_tensor_shape(tied_weight_name, [2_u64, 3_u64])
        .with_tensor_shape(output_norm_name, [2_u64]);
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write tied fixture");
    let runtime_source =
        crate::validate_ggml_runtime_source_path(&runtime_path).expect("validate tied fixture");
    let reader = GgufTensorDataReader::from_runtime_source(&runtime_source).expect("reader");

    crate::test_process_env::with_test_process_env(
        [(OPENASR_QWEN3_LLM_LOGITS_GGML_ENV, Some(OsString::from("1")))],
        || {
            let embedding =
                load_mapped_token_embedding_table_from_reader(&reader, tied_weight_name, 2, 3)
                    .expect("mapped embedding");
            let logits = load_llm_logits_head_from_reader_with_tensor_names(
                &reader,
                2,
                3,
                output_norm_name,
                tied_weight_name,
                DEFAULT_RMS_NORM_EPSILON,
                GgmlCpuGraphBackend::Cpu,
            )
            .expect("mapped tied logits");
            assert_eq!(
                logits.fused_top1_spec().unwrap().output_weight_tensor_name,
                tied_weight_name
            );
            let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
            let loaded = runner.load_gguf_weight_context(&runtime_source).unwrap();
            let mut tied = logits
                .new_decoder_runtime(GgmlCpuGraphBackend::Cpu, Some(&loaded), false)
                .unwrap();
            assert!(matches!(
                tied.executor.as_ref().unwrap().output_weight,
                LlmWeightHandle::Loaded(_)
            ));
            drop(loaded);
            let mut standalone = logits.new_runtime(GgmlCpuGraphBackend::Cpu).unwrap();
            for hidden in [[1.0, 2.0], [-1.0, 0.25]] {
                assert_eq!(
                    tied.compute_logits_for_last_hidden(&logits, &hidden)
                        .unwrap(),
                    standalone
                        .compute_logits_for_last_hidden(&logits, &hidden)
                        .unwrap()
                );
            }
            let embedding_payload = embedding.mapped_payload().expect("mapped embedding view");
            let logits_payload = logits
                .mapped_output_weight_payload()
                .expect("mapped logits view");
            assert!(
                embedding_payload.shares_backing_range(logits_payload),
                "tied consumers must retain views into one physical mmap range"
            );
        },
    );
}

#[test]
fn logits_head_hidden_vocab_layout_matches_manual_matmul() {
    let head = Qwen3AsrLlmLogitsHead {
        runtime_identity: next_logits_head_runtime_identity(),
        d_model: 2,
        vocab_size: 3,
        rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
        output_norm_weight: vec![1.0, 1.0],
        output_weight_tensor_name: OUTPUT_WEIGHT_TENSOR_NAME,
        output_weight_values: Some(vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0,
        ]),
        output_weight_layout: OutputWeightLayout::HiddenVocab,
        ggml_output_weight: None,
    };
    let logits = head
        .compute_logits_for_last_hidden(&[1.0, 2.0])
        .expect("logits");
    assert_eq!(logits.len(), 3);
    assert!(logits.iter().all(|value| value.is_finite()));
}

#[test]
fn logits_head_rejects_wrong_hidden_size() {
    let head = Qwen3AsrLlmLogitsHead {
        runtime_identity: next_logits_head_runtime_identity(),
        d_model: 4,
        vocab_size: 8,
        rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
        output_norm_weight: vec![1.0; 4],
        output_weight_tensor_name: OUTPUT_WEIGHT_TENSOR_NAME,
        output_weight_values: Some(vec![0.0; 32]),
        output_weight_layout: OutputWeightLayout::HiddenVocab,
        ggml_output_weight: None,
    };
    let error = head
        .compute_logits_for_last_hidden(&[0.0; 3])
        .expect_err("wrong hidden size must fail");
    assert!(matches!(
        error,
        Qwen3AsrLlmLogitsHeadError::InvalidHiddenStateShape { .. }
    ));
}

#[test]
fn logits_head_host_batch_matches_concatenated_single_rows() {
    let head = Qwen3AsrLlmLogitsHead {
        runtime_identity: next_logits_head_runtime_identity(),
        d_model: 2,
        vocab_size: 3,
        rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
        output_norm_weight: vec![0.75, 1.25],
        output_weight_tensor_name: OUTPUT_WEIGHT_TENSOR_NAME,
        output_weight_values: Some(vec![
            0.1, 0.2, //
            0.3, -0.4, //
            -0.5, 0.6,
        ]),
        output_weight_layout: OutputWeightLayout::VocabHidden,
        ggml_output_weight: None,
    };
    let hidden = [1.0, 2.0, 2.0, 1.0, -1.0, 0.5];
    let batch = head
        .compute_logits_for_hidden_rows(&hidden, 3)
        .expect("host batch logits");
    let expected = hidden
        .chunks_exact(2)
        .flat_map(|row| {
            head.compute_logits_for_last_hidden(row)
                .expect("single-row logits")
        })
        .collect::<Vec<_>>();
    assert_eq!(batch, expected);
}

#[test]
fn logits_head_batch_rejects_empty_mismatched_and_non_finite_rows() {
    let head = ggml_logits_head(vec![1.0, 1.0]);
    let mut runtime = head
        .new_runtime(GgmlCpuGraphBackend::Cpu)
        .expect("build explicit logits runtime");
    assert!(matches!(
        runtime.compute_top1_tokens_for_hidden_rows(&head, &[], 0),
        Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenRowsShape { .. })
    ));
    assert!(matches!(
        runtime.compute_logits_for_hidden_rows(&head, &[], 0),
        Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenRowsShape { .. })
    ));
    assert!(matches!(
        runtime.compute_top1_tokens_for_hidden_rows(&head, &[1.0, 2.0, 3.0], 2),
        Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenRowsShape { .. })
    ));
    assert!(matches!(
        runtime.compute_logits_for_hidden_rows(&head, &[1.0, 2.0, 3.0], 2),
        Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenRowsShape { .. })
    ));
    assert!(matches!(
        runtime.compute_top1_tokens_for_hidden_rows(&head, &[1.0, f32::NAN, 2.0, 3.0], 2,),
        Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs)
    ));
    assert!(matches!(
        runtime.compute_logits_for_hidden_rows(&head, &[1.0, f32::NAN, 2.0, 3.0], 2,),
        Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs)
    ));
}

#[test]
fn logits_row_postcondition_rejects_wrong_shape_and_non_finite_outputs() {
    assert!(matches!(
        validate_logits_rows(vec![1.0, 2.0], 1, 3),
        Err(Qwen3AsrLlmLogitsHeadError::InvalidLogitsRowsShape { .. })
    ));
    assert!(matches!(
        validate_logits_rows(vec![1.0, f32::NAN, 2.0], 1, 3),
        Err(Qwen3AsrLlmLogitsHeadError::NonFiniteOutputs)
    ));
    assert!(matches!(
        validate_logits_rows(vec![1.0, f32::INFINITY, 2.0], 1, 3),
        Err(Qwen3AsrLlmLogitsHeadError::NonFiniteOutputs)
    ));
}

#[test]
fn logits_head_layout_resolves_hidden_vocab_for_canonical_dims() {
    let layout = resolve_output_weight_layout(&[1024, 151936], 1024, 151936)
        .expect("canonical dims should resolve");
    assert_eq!(layout, OutputWeightLayout::VocabHidden);
}

#[test]
fn logits_head_layout_resolves_vocab_hidden_for_transposed_dims() {
    let layout = resolve_output_weight_layout(&[151936, 1024], 1024, 151936)
        .expect("transposed dims should resolve");
    assert_eq!(layout, OutputWeightLayout::HiddenVocab);
}

#[test]
fn logits_head_env_flag_defaults_when_unset() {
    assert!(parse_env_flag(None, true));
    assert!(!parse_env_flag(None, false));
}

#[test]
fn logits_head_env_flag_accepts_common_true_false_values() {
    for value in ["1", "true", "yes", "on", " TRUE "] {
        assert!(
            parse_env_flag(Some(value), false),
            "expected true for value {value}"
        );
    }
    for value in ["0", "false", "no", "off", " Off "] {
        assert!(
            !parse_env_flag(Some(value), true),
            "expected false for value {value}"
        );
    }
}

#[test]
fn logits_head_env_flag_falls_back_to_default_for_unknown_values() {
    assert!(parse_env_flag(Some("maybe"), true));
    assert!(!parse_env_flag(Some("maybe"), false));
}

#[test]
fn logits_head_ggml_default_enabled_for_all_backends() {
    assert!(logits_head_ggml_default_enabled_for_backend(
        GgmlCpuGraphBackend::Metal
    ));
    assert!(logits_head_ggml_default_enabled_for_backend(
        GgmlCpuGraphBackend::Gpu
    ));
    assert!(logits_head_ggml_default_enabled_for_backend(
        GgmlCpuGraphBackend::Cpu
    ));
}

#[test]
fn logits_head_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Qwen3AsrLlmLogitsHead>();
}

fn ggml_logits_head(output_norm_weight: Vec<f32>) -> Qwen3AsrLlmLogitsHead {
    // A valid rank-2 [d_model x vocab_size] f32 weight for d_model=2,
    // vocab_size=3, matching the fused-logits fixture in
    // `test_support::tests::fused_logits_top1_selects_first_token_on_equal_logit_tie`.
    let output_weight_values: [f32; 6] = [
        0.1, 0.0, //
        0.3, 0.0, //
        0.3, 0.0,
    ];
    Qwen3AsrLlmLogitsHead {
        runtime_identity: next_logits_head_runtime_identity(),
        d_model: 2,
        vocab_size: 3,
        rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
        output_norm_weight,
        output_weight_tensor_name: OUTPUT_WEIGHT_TENSOR_NAME,
        output_weight_values: Some(output_weight_values.to_vec()),
        output_weight_layout: OutputWeightLayout::VocabHidden,
        ggml_output_weight: Some(OwnedGgmlLogitsWeight {
            ggml_type: crate::ggml_runtime::GGML_TYPE_F32,
            dims: vec![2, 3],
            payload: LogitsWeightPayload::TestBytes(
                output_weight_values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ),
        }),
    }
}

#[test]
fn fused_logits_spec_is_available_when_native_weight_is_bound() {
    let head = ggml_logits_head(vec![1.0, 1.0]);
    let spec = head
        .fused_top1_spec()
        .expect("native output weight must describe a fused lm-head");
    assert_eq!(spec.d_model, 2);
    assert_eq!(spec.vocab_size, 3);
    assert_eq!(spec.output_weight_dims, [2, 3].as_slice());
}

#[test]
fn explicit_runtime_reuses_one_native_graph_and_rejects_head_aliasing() {
    let first = ggml_logits_head(vec![1.0, 1.0]);
    let mut runtime = first
        .new_runtime(GgmlCpuGraphBackend::Cpu)
        .expect("build explicit logits runtime");
    let first_logits = runtime
        .compute_logits_for_last_hidden(&first, &[1.0, 2.0])
        .expect("first call");
    let prepared_nodes = runtime.reused_logits_prepared_node_count_for_test();
    assert_eq!(runtime.reused_logits_row_count_for_test(), Some(1));
    assert!(prepared_nodes.is_some_and(|count| count > 0));
    let second_logits = runtime
        .compute_logits_for_last_hidden(&first, &[1.0, 2.0])
        .expect("same owner reuses its graph");
    assert_eq!(first_logits, second_logits);
    assert_eq!(runtime.reused_logits_row_count_for_test(), Some(1));
    assert_eq!(
        runtime.reused_logits_prepared_node_count_for_test(),
        prepared_nodes,
        "second serial decode must keep the prepared logits graph"
    );
    let first_token = runtime
        .compute_top1_token_for_last_hidden(&first, &[1.0, 2.0])
        .expect("top-1 after reused logits");
    let second_token = runtime
        .compute_top1_token_for_last_hidden(&first, &[1.0, 2.0])
        .expect("top-1 stays stable");
    assert_eq!(first_token, second_token);

    let distinct_head = ggml_logits_head(vec![1.0, 1.0]);
    assert!(matches!(
        runtime.compute_top1_token_for_last_hidden(&distinct_head, &[1.0, 2.0]),
        Err(Qwen3AsrLlmLogitsHeadError::RuntimeHeadMismatch)
    ));
}

#[test]
fn logits_runtime_drops_persistent_graph_at_request_end() {
    let head = ggml_logits_head(vec![1.0, 1.0]);
    let mut runtime = head
        .new_runtime(GgmlCpuGraphBackend::Cpu)
        .expect("build explicit logits runtime");
    runtime
        .compute_logits_for_last_hidden(&head, &[1.0, 2.0])
        .expect("first call");
    assert_eq!(runtime.reused_logits_row_count_for_test(), Some(1));
    runtime.release_request_compute_residency();
    assert_eq!(runtime.reused_logits_row_count_for_test(), None);
    runtime
        .compute_logits_for_last_hidden(&head, &[1.0, 2.0])
        .expect("rebuild after request-end release");
    assert_eq!(runtime.reused_logits_row_count_for_test(), Some(1));
}

#[test]
fn explicit_runtime_batch_top1_matches_repeated_single_row_graphs() {
    let head = ggml_logits_head(vec![1.0, 0.75]);
    let hidden = [1.0, 2.0, 2.0, 1.0, -1.0, 0.5];
    let mut runtime = head
        .new_runtime(GgmlCpuGraphBackend::Cpu)
        .expect("build explicit logits runtime");
    let batched_logits = runtime
        .compute_logits_for_hidden_rows(&head, &hidden, 3)
        .expect("batched logits");
    let repeated_logits = hidden
        .chunks_exact(2)
        .flat_map(|row| {
            runtime
                .compute_logits_for_last_hidden(&head, row)
                .expect("single-row logits")
        })
        .collect::<Vec<_>>();
    assert_eq!(batched_logits, repeated_logits);
    assert_eq!(
        runtime.reused_logits_row_count_for_test(),
        Some(1),
        "serial follow-up must rebuild the persistent logits graph for n_seq=1"
    );
    let batched = runtime
        .compute_top1_tokens_for_hidden_rows(&head, &hidden, 3)
        .expect("batched top-1");
    let repeated = hidden
        .chunks_exact(2)
        .map(|row| {
            runtime
                .compute_top1_token_for_last_hidden(&head, row)
                .expect("single-row top-1")
        })
        .collect::<Vec<_>>();
    assert_eq!(batched, repeated);
}

#[test]
fn noncanonical_tied_root_does_not_authorize_loaded_binding() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("prefixed.gguf");
    let name = "llm.token_embd.weight";
    let spec = TinyGgufFixtureSpec::new(BTreeMap::new())
        .with_tensor_shape(name, [2_u64, 3_u64])
        .with_tensor_shape("output_norm.weight", [2_u64]);
    write_tiny_gguf_runtime_source(&path, &spec).unwrap();
    let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
    let reader = GgufTensorDataReader::from_runtime_source(&source).unwrap();
    let cpu = GgmlCpuGraphBackend::Cpu;
    let head = load_llm_logits_head_from_reader_with_tensor_names(
        &reader,
        2,
        3,
        "output_norm.weight",
        name,
        DEFAULT_RMS_NORM_EPSILON,
        cpu,
    )
    .unwrap();
    assert!(!head.fused_top1_spec().unwrap().can_bind_token_embedding);
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let loaded = runner.load_gguf_weight_context(&source).unwrap();
    let runtime = head.new_decoder_runtime(cpu, Some(&loaded), false).unwrap();
    assert!(matches!(
        runtime.executor.unwrap().output_weight,
        LlmWeightHandle::Arena(_)
    ));
}
