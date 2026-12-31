use super::decoder_test_support::load_qwen3_llm_attention_projections_from_reader;
use super::runtime_contract::Qwen3AsrExecutionMetadata;
use super::tensor_names::llm_layer_tensor_names;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlKvElementType, GgufTensorDataReader,
    ResolvedFamilyRuntimeInput,
};
use crate::nn::causal_lm::test_support;
use crate::nn::causal_lm::{
    LlmLayerAttentionProjection, LlmLayerKvCacheState, LlmWholeDecoderGraphExecutor,
    LlmWholeStepOutput, QwenWholeDecoderPlan, qwen_llm_uses_resident_kv_graph,
    test_support::deterministic_prefill_hidden,
};
use crate::nn::decoder::LlmKvCachePolicy;
use std::{collections::BTreeMap, path::PathBuf};

use crate::models::qwen::runtime_contract::parse_qwen3_execution_metadata;

use crate::testing::{
    TinyGgufFixtureSpec, with_forced_cpu_backend_for_test, write_tiny_gguf_runtime_source,
};

use crate::{read_gguf_metadata_from_runtime_source, validate_ggml_runtime_source_path};

const QWEN_PREFILL_REAL_PACK_ENV: &str = "OPENASR_QWEN_PREFILL_REAL_PACK";

const QWEN_PREFILL_TOKENS_ENV: &str = "OPENASR_QWEN_PREFILL_TOKENS";

const QWEN_PREFILL_CHUNK_TOKENS_ENV: &str = "OPENASR_QWEN_PREFILL_CHUNK_TOKENS";

fn metadata_only_decoder_fixture(
    k_as_f16: bool,
) -> (
    tempfile::TempDir,
    crate::GgmlRuntimeSource,
    Qwen3AsrExecutionMetadata,
) {
    let metadata = Qwen3AsrExecutionMetadata {
        sample_rate_hz: 16_000,
        n_mels: 8,
        n_fft: 400,
        win_length: 400,
        hop_length: 160,
        audio_layers: 1,
        audio_d_model: 16,
        audio_heads: 2,
        llm_layers: 1,
        llm_d_model: 16,
        llm_heads: 2,
        llm_kv_heads: 2,
        llm_head_dim: 8,
        vocab_size: 32,
        llm_max_positions: 256,
        audio_start_token_id: 2,
        audio_end_token_id: 3,
        audio_pad_token_id: 4,
        eos_token_id: 0,
        pad_token_id: 6,
    };
    let names = llm_layer_tensor_names(0);
    let k_weight_name = names.attn_k_weight.clone();
    let mut spec = TinyGgufFixtureSpec::new(BTreeMap::new())
        .with_tensor_shape(super::tensor_names::TOKEN_EMBD_WEIGHT, [16_u64, 32_u64])
        .with_tensor_shape(super::tensor_names::OUTPUT_NORM_WEIGHT, [16_u64])
        .with_tensor_shape(super::tensor_names::OUTPUT_WEIGHT, [16_u64, 32_u64])
        .with_tensor_shape(names.attn_norm_weight, [16_u64])
        .with_tensor_shape(names.attn_q_weight, [16_u64, 16_u64])
        .with_tensor_shape(k_weight_name.clone(), [16_u64, 16_u64])
        .with_tensor_shape(names.attn_v_weight, [16_u64, 16_u64])
        .with_tensor_shape(names.attn_output_weight, [16_u64, 16_u64])
        .with_tensor_shape(names.attn_q_norm_weight, [8_u64])
        .with_tensor_shape(names.attn_k_norm_weight, [8_u64])
        .with_tensor_shape(names.ffn_norm_weight, [16_u64])
        // ggml [in, out]: gate/up = [d_model, ffn_dim], down = [ffn_dim, d_model]
        .with_tensor_shape(names.ffn_gate_weight, [16_u64, 32_u64])
        .with_tensor_shape(names.ffn_up_weight, [16_u64, 32_u64])
        .with_tensor_shape(names.ffn_down_weight, [32_u64, 16_u64]);
    if k_as_f16 {
        spec = spec.with_tensor_f16(k_weight_name);
    }
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("metadata-only-decoder.gguf");
    write_tiny_gguf_runtime_source(&path, &spec).expect("write decoder fixture");
    let source = validate_ggml_runtime_source_path(&path).expect("validate decoder fixture");
    (temp, source, metadata)
}

#[test]
#[ignore = "requires verified OPENASR_QWEN_PREFILL_REAL_PACK"]
fn fresh_single_slot_matches_host_kv_across_chunks() {
    use crate::ggml_runtime::{AutoGpuPolicy, RequestBackendPreference};
    use crate::nn::causal_lm::{SlotId, resolve_qwen_family_production_kv_cache_policy};
    let source = validate_ggml_runtime_source_path(qwen_prefill_real_pack_path()).unwrap();
    let metadata =
        qwen_prefill_execution_metadata(&read_gguf_metadata_from_runtime_source(&source).unwrap());
    let reader = GgufTensorDataReader::from_runtime_source(&source).unwrap();
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).unwrap();
    let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(&source).unwrap();
    let backend = GgmlCpuGraphConfig::runtime_default().backend;
    let runtime = ResolvedFamilyRuntimeInput::resolve(
        Some(if backend == GgmlCpuGraphBackend::Cpu {
            RequestBackendPreference::CpuOnly
        } else {
            RequestBackendPreference::Accelerated
        }),
        AutoGpuPolicy::AllBackends,
    );
    let create = || {
        LlmWholeDecoderGraphExecutor::new_from_plan_with_preflight(&plan, &preflight, runtime)
            .unwrap()
    };
    let q =
        resolve_qwen_family_production_kv_cache_policy(backend, metadata.llm_head_dim).to_spec();
    let d = metadata.llm_d_model;
    let kw = metadata.llm_kv_heads * metadata.llm_head_dim;
    let limit = 160;
    let data = deterministic_prefill_hidden(d, 149);
    let ranges = [
        0..32,
        32..128,
        128..145,
        145..146,
        146..147,
        147..148,
        148..149,
    ];
    let head =
        super::load_qwen3_llm_logits_head_from_reader(&reader, &source, metadata, backend).unwrap();
    let mut logits = head.new_runtime(backend).unwrap();
    let mut select = |values: &[f32]| {
        let row = logits
            .compute_logits_for_last_hidden(&head, &values[values.len() - d..])
            .unwrap();
        assert!(row.iter().all(|x| x.is_finite()));
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let mut old = create();
    let mut host = (0..metadata.llm_layers)
        .map(|_| {
            LlmLayerKvCacheState::new_with_element_type(
                limit,
                metadata.llm_kv_heads,
                metadata.llm_head_dim,
                q.host,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for span in ranges.iter().cloned() {
        let h = &data[span.start * d..span.end * d];
        let out = if span.len() == 1 {
            old.run_step(h, span.start, &host, 1_000_000.0)
        } else {
            old.run_prefill_chunk(h, span.len(), span.start, span.end, &host, 1_000_000.0)
        }
        .unwrap();
        for (cache, (k, v)) in host.iter_mut().zip(out.layer_kv.iter()) {
            for (i, p) in span.clone().enumerate() {
                cache
                    .write(p, &k[i * kw..(i + 1) * kw], &v[i * kw..(i + 1) * kw])
                    .unwrap();
            }
        }
        expected.push(select(&out.hidden));
    }
    drop((old, host));
    let mut candidate = create();
    assert_eq!(
        candidate.graph_lane(),
        (
            backend,
            GgmlCpuGraphConfig::resolve_runtime_scheduler_usage()
        )
    );
    let id = SlotId(21);
    let mut slot = candidate.new_fresh_slot_kv(id, limit).unwrap();
    let kv_bytes = q.host.row_nbytes(metadata.llm_head_dim).unwrap()
        * metadata.llm_layers
        * metadata.llm_kv_heads
        * limit
        * 2;
    let actual = slot.backend_bytes().unwrap();
    assert!(
        actual >= kv_bytes as u64 && actual - (kv_bytes as u64) <= 512 * metadata.llm_layers as u64
    );
    eprintln!(
        "fresh slot: lane={:?} kv_payload={kv_bytes} backend_capacity={actual}",
        candidate.graph_lane()
    );
    for (span, &selected) in ranges.iter().cloned().zip(&expected) {
        let h = &data[span.start * d..span.end * d];
        if span.start == 32 {
            assert!(
                matches!(
                    candidate.run_fresh_slot(&mut slot, id, 31, h, false, 1_000_000.0),
                    Err(crate::ggml_runtime::GgmlCpuGraphError::UnsupportedInputs { .. })
                ),
                "overlapping rows must not be rewritten"
            );
            assert!(
                matches!(
                    candidate.run_fresh_slot(&mut slot, id, 33, h, false, 1_000_000.0),
                    Err(crate::ggml_runtime::GgmlCpuGraphError::UnsupportedInputs { .. })
                ),
                "unwritten rows must not become visible across the seam"
            );
        }
        let actual = if matches!(span.start, 145 | 146) {
            candidate.run_reusable_slot_step(&mut slot, id, span.start, h, 1_000_000.0)
        } else {
            candidate.run_fresh_slot(&mut slot, id, span.start, h, false, 1_000_000.0)
        }
        .unwrap();
        assert!(actual.layer_kv.is_empty());
        assert_eq!(slot.backend_bytes(), Some(kv_bytes as u64));
        assert_eq!(
            select(&actual.hidden),
            selected,
            "token selection diverged after prefix {}",
            span.end
        );
    }
    use crate::ggml_runtime::{
        GgmlCpuGraphError, arm_thread_job_cancel_flag, disarm_thread_job_cancel_flag_if_current,
    };
    let cancel = crate::api::backend::TranscriptionControl::new();
    cancel.request_cancel();
    let flag = cancel.cancel_flag();
    let previous = arm_thread_job_cancel_flag(Some(flag.clone()));
    let aborted = candidate.run_fresh_slot(&mut slot, id, 149, &data[..d], false, 1_000_000.0);
    assert!(disarm_thread_job_cancel_flag_if_current(&flag, previous));
    assert!(
        matches!(aborted, Err(GgmlCpuGraphError::Aborted)),
        "{:?}",
        aborted.err()
    );
    assert!(slot.backend_bytes().is_none());
    assert!(matches!(
        candidate.run_fresh_slot(&mut slot, id, 149, &data[..d], false, 1_000_000.0),
        Err(GgmlCpuGraphError::GraphSessionPoisoned)
    ));
    drop(slot);
    let mut slot = candidate.new_fresh_slot_kv(id, limit).unwrap();
    let first = candidate
        .run_fresh_slot(&mut slot, id, 0, &data[..32 * d], false, 1_000_000.0)
        .unwrap();
    assert_eq!(select(&first.hidden), expected[0]);

    crate::ggml_runtime::install_test_graph_compute_status_override(
        crate::ggml_runtime::ffi::GGML_STATUS_FAILED,
    );
    assert!(matches!(
        candidate.run_reusable_slot_step(&mut slot, id, 32, &data[32 * d..33 * d], 1_000_000.0),
        Err(GgmlCpuGraphError::ComputeFailed { .. })
    ));
    assert!(slot.backend_bytes().is_none());
    assert!(matches!(
        candidate.run_reusable_slot_step(&mut slot, id, 32, &data[32 * d..33 * d], 1_000_000.0),
        Err(GgmlCpuGraphError::GraphSessionPoisoned)
    ));
    drop(slot);
    let mut next = candidate.new_fresh_slot_kv(id, limit).unwrap();
    let first = candidate
        .run_fresh_slot(&mut next, id, 0, &data[..32 * d], false, 1_000_000.0)
        .unwrap();
    assert_eq!(select(&first.hidden), expected[0]);
}

#[test]
fn serial_session_recovers_from_cancel_and_compute_failure() {
    use crate::ggml_runtime::{AutoGpuPolicy, RequestBackendPreference};
    use crate::models::seq2seq_greedy_decode::{
        Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeStepExecutor, Seq2SeqGreedyDecodeStepInput,
    };
    use crate::nn::causal_lm::{
        LlmKvCacheCapacity, LlmPromptTokenInput, LlmSerialPrefill, SerialDecodeOptions,
        SerialDecodeSession,
    };
    let (_temp, source, metadata) = metadata_only_decoder_fixture(false);
    let reader = GgufTensorDataReader::from_runtime_source(&source).unwrap();
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).unwrap();
    let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(&source).unwrap();
    let runtime = ResolvedFamilyRuntimeInput::resolve(
        Some(RequestBackendPreference::CpuOnly),
        AutoGpuPolicy::AllBackends,
    );
    let embedding =
        super::token_embedding::load_qwen3_token_embedding_table_from_reader(&reader, metadata)
            .unwrap();
    let head = super::load_qwen3_llm_logits_head_from_reader(
        &reader,
        &source,
        metadata,
        GgmlCpuGraphBackend::Cpu,
    )
    .unwrap();
    let mut logits = head.new_runtime(GgmlCpuGraphBackend::Cpu).unwrap();
    let prompt = [2, 4, 3];
    let first = Seq2SeqGreedyDecodeStepInput {
        initial_prompt_tokens: &prompt,
        generated_tokens: &[],
        step_index: 0,
    };
    let next = Seq2SeqGreedyDecodeStepInput {
        initial_prompt_tokens: &prompt,
        generated_tokens: &[1],
        step_index: 1,
    };
    let active = crate::TranscriptionControl::new();
    let canceled = crate::TranscriptionControl::new();
    canceled.request_cancel();
    for (runtime, prefill) in [
        (runtime, LlmSerialPrefill::Whole),
        (
            runtime.for_serial_cpu_resident_kv(),
            LlmSerialPrefill::Resident,
        ),
    ] {
        let mut decoder =
            LlmWholeDecoderGraphExecutor::new_from_plan_with_preflight(&plan, &preflight, runtime)
                .unwrap();
        macro_rules! start {
            ($control:expr) => {
                SerialDecodeSession::new(
                    &mut decoder,
                    &head,
                    &mut logits,
                    &embedding,
                    LlmPromptTokenInput {
                        token_ids: prompt.to_vec(),
                        audio_rows: vec![0.25; metadata.llm_d_model],
                        audio_positions: vec![1],
                    },
                    LlmKvCacheCapacity::new(8, 32).unwrap(),
                    $control,
                    SerialDecodeOptions {
                        rope_theta: 1_000_000.0,
                        prefill,
                        allow_top1: false,
                        profile: None,
                    },
                )
                .unwrap()
            };
        }
        {
            let mut session = start!(&canceled);
            assert!(matches!(
                session.decode_step_logits(first.clone()),
                Err(Seq2SeqGreedyDecodeError::Canceled)
            ));
        }
        decoder.release_session_scoped_buffers();
        let first_logits = {
            let mut session = start!(&active);
            let expected = session.decode_step_logits(first.clone()).unwrap();
            crate::ggml_runtime::install_test_graph_compute_status_override(
                crate::ggml_runtime::ffi::GGML_STATUS_FAILED,
            );
            assert!(matches!(
                session.decode_step_logits(next.clone()),
                Err(Seq2SeqGreedyDecodeError::DecoderStepFailed { .. })
            ));
            expected
        };
        decoder.release_session_scoped_buffers();
        let mut session = start!(&active);
        assert_eq!(
            session.decode_step_logits(first.clone()).unwrap(),
            first_logits
        );
        assert_eq!(
            session
                .decode_step_logits(next.clone())
                .unwrap()
                .logits
                .len(),
            metadata.vocab_size
        );
    }
}

#[test]
fn serial_cpu_resident_prefill_recovers_after_cancel_and_poison() {
    let (_temp, source, metadata) = metadata_only_decoder_fixture(false);
    let reader = GgufTensorDataReader::from_runtime_source(&source).unwrap();
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).unwrap();
    test_support::check_cancel_and_recovery(&source, plan);
}

#[test]
fn whole_decoder_plan_retains_no_weight_payload_and_materializes_one_layer_at_a_time() {
    let (_temp, source, metadata) = metadata_only_decoder_fixture(false);
    let reader = GgufTensorDataReader::from_runtime_source(&source).expect("reader");
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).expect("decoder plan");
    test_support::check_materialization_peak(&source, plan);
}

#[test]
fn split_loaded_qkv_binds_pack_roots_and_matches_fused_prefill() {
    let (_temp, source, metadata) = metadata_only_decoder_fixture(false);
    let reader = GgufTensorDataReader::from_runtime_source(&source).expect("reader");
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).expect("decoder plan");
    test_support::check_split_qkv_parity(&source, plan, metadata.llm_d_model);
}

#[test]
fn stateless_prefill_matches_full_hidden_without_materializing_kv() {
    let (_temp, source, metadata) = metadata_only_decoder_fixture(false);
    let reader = GgufTensorDataReader::from_runtime_source(&source).expect("reader");
    let projections = load_qwen3_llm_attention_projections_from_reader(&reader, metadata)
        .expect("synthetic projections");
    let hidden = deterministic_prefill_hidden(metadata.llm_d_model, 7);

    let mut full =
        LlmWholeDecoderGraphExecutor::new(&projections, Some(&source), GgmlCpuGraphBackend::Cpu)
            .expect("full prefill executor");
    let full = full
        .run_prefill(&hidden, 7, 1_000_000.0)
        .expect("full prefill");

    let mut stateless =
        LlmWholeDecoderGraphExecutor::new(&projections, Some(&source), GgmlCpuGraphBackend::Cpu)
            .expect("stateless prefill executor");
    let stateless = stateless
        .run_stateless_prefill(&hidden, 7, 1_000_000.0)
        .expect("stateless prefill");

    assert_eq!(stateless.hidden, full.hidden);
    assert!(stateless.layer_kv.is_empty());
    assert_eq!(full.layer_kv.len(), metadata.llm_layers);
}

#[test]
fn prepared_plan_compile_seam_is_the_sole_backend_materialize_entry() {
    // Structural-adoption gate: the shared compile request is the only
    // way Qwen-shaped adapters turn a host-owned plan into a monomorphic
    // executor. Geometry is not re-derived from metadata here; performance
    // still requires an external receipt.
    let (_temp, source, metadata) = metadata_only_decoder_fixture(false);
    let reader = GgufTensorDataReader::from_runtime_source(&source).expect("reader");
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).expect("decoder plan");
    test_support::check_prepared_compile(&source, plan, metadata.llm_d_model);
}

#[test]
fn whole_decoder_plan_uses_split_qkv_when_storage_types_differ() {
    let (_temp, source, metadata) = metadata_only_decoder_fixture(true);
    let reader = GgufTensorDataReader::from_runtime_source(&source).expect("reader");
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).expect("decoder plan");
    test_support::check_split_qkv_storage(plan);
}

#[test]
#[ignore = "manual real-pack harness: set OPENASR_QWEN_PREFILL_REAL_PACK to a qwen .oasr model pack"]
fn qwen_llm_prefill_real_pack_cpu_matches_serial() {
    with_forced_cpu_backend_for_test(|| {
        let report = run_qwen_real_pack_prefill_parity(Qwen3AsrPrefillParityMode::Whole);
        report.assert_close();
    });
}

#[test]
#[ignore = "manual real-pack diagnostic: set OPENASR_QWEN_PREFILL_REAL_PACK and OPENASR_GGML_BACKEND=hip/vulkan/cuda/metal"]
fn qwen_llm_prefill_real_pack_selected_backend_diagnostics() {
    let report = run_qwen_real_pack_prefill_parity(Qwen3AsrPrefillParityMode::Whole);
    report.assert_finite();
}

#[test]
#[ignore = "manual real-pack cross-backend diagnostic: set OPENASR_QWEN_PREFILL_REAL_PACK and OPENASR_GGML_BACKEND=hip/vulkan/cuda/metal"]
fn qwen_llm_prefill_real_pack_selected_backend_matches_cpu() {
    let runtime_path = qwen_prefill_real_pack_path();
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("valid qwen runtime source");
    let metadata = read_gguf_metadata_from_runtime_source(&runtime_source)
        .expect("read qwen runtime metadata");
    let metadata = qwen_prefill_execution_metadata(&metadata);
    let token_count = qwen_prefill_token_count(metadata);
    let hidden = deterministic_prefill_hidden(metadata.llm_d_model, token_count);
    let reader =
        GgufTensorDataReader::from_path(runtime_source.path()).expect("qwen tensor reader");
    let projections =
        load_qwen3_llm_attention_projections_from_reader(&reader, metadata).expect("llm layers");
    let selected_backend = GgmlCpuGraphConfig::runtime_default().backend;
    assert_ne!(
        selected_backend,
        crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        "cross-backend diagnostic requires an accelerated backend"
    );
    let cpu = run_qwen_whole_prefill_on_backend(
        &projections,
        &runtime_source,
        token_count,
        &hidden,
        crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
    );
    let selected = run_qwen_whole_prefill_on_backend(
        &projections,
        &runtime_source,
        token_count,
        &hidden,
        selected_backend,
    );

    let mut hidden_stats = VectorDiffStats::default();
    hidden_stats.extend_pairs(&selected.hidden, &cpu.hidden);
    eprintln!(
        "qwen cross-backend prefill backend={selected_backend:?} token_count={token_count} hidden_max_abs={:.6} hidden_cosine={:.9}",
        hidden_stats.max_abs,
        hidden_stats.cosine(),
    );
    assert!(hidden_stats.is_finite(), "hidden diff stats must be finite");
    assert_eq!(selected.layer_kv.len(), cpu.layer_kv.len());
    for (layer, ((selected_k, selected_v), (cpu_k, cpu_v))) in
        selected.layer_kv.iter().zip(&cpu.layer_kv).enumerate()
    {
        let mut key_stats = VectorDiffStats::default();
        key_stats.extend_pairs(selected_k, cpu_k);
        let mut value_stats = VectorDiffStats::default();
        value_stats.extend_pairs(selected_v, cpu_v);
        eprintln!(
            "qwen cross-backend layer={layer} key_max_abs={:.6} key_cosine={:.9} value_max_abs={:.6} value_cosine={:.9}",
            key_stats.max_abs,
            key_stats.cosine(),
            value_stats.max_abs,
            value_stats.cosine(),
        );
        assert!(
            key_stats.is_finite() && value_stats.is_finite(),
            "layer {layer} KV diff stats must be finite"
        );
    }
}

#[test]
#[ignore = "manual real-pack GPU harness: set OPENASR_QWEN_PREFILL_REAL_PACK and OPENASR_GGML_BACKEND=hip/vulkan/cuda/metal"]
fn qwen_llm_chunked_prefill_real_pack_selected_backend_matches_serial() {
    let report = run_qwen_real_pack_prefill_parity(Qwen3AsrPrefillParityMode::Chunked {
        chunk_size: qwen_prefill_chunk_size(),
    });
    report.assert_close();
}

#[test]
#[ignore = "manual real-pack GPU harness: set OPENASR_QWEN_PREFILL_REAL_PACK and OPENASR_GGML_BACKEND=hip/vulkan/cuda/metal"]
fn qwen_llm_policy_prefill_real_pack_selected_backend_matches_serial() {
    let report = run_qwen_real_pack_prefill_parity(Qwen3AsrPrefillParityMode::Policy);
    report.assert_close();
}

#[test]
#[ignore = "requires OPENASR_QWEN_PREFILL_REAL_PACK and a Metal device"]
fn metal_resident_prefill_matches_incremental_prefixes_and_resets() {
    let source = validate_ggml_runtime_source_path(qwen_prefill_real_pack_path()).unwrap();
    let metadata =
        qwen_prefill_execution_metadata(&read_gguf_metadata_from_runtime_source(&source).unwrap());
    let reader = GgufTensorDataReader::from_runtime_source(&source).unwrap();
    let plan = QwenWholeDecoderPlan::for_qwen3_asr(&reader, metadata).unwrap();
    let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(&source).unwrap();
    let runtime = ResolvedFamilyRuntimeInput::resolve(
        Some(crate::ggml_runtime::RequestBackendPreference::Accelerated),
        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
    );
    assert_eq!(runtime.backend(), GgmlCpuGraphBackend::Metal);
    assert!(qwen_llm_uses_resident_kv_graph(runtime));
    let mut decoder =
        LlmWholeDecoderGraphExecutor::new_from_plan_with_preflight(&plan, &preflight, runtime)
            .unwrap();
    let control = std::sync::Arc::new(crate::TranscriptionControl::new());
    let width = metadata.llm_d_model;
    let mut hidden = deterministic_prefill_hidden(width, 514);
    // On production KV, overwrite a row in the middle of the prefix. The
    // result must be independent of all future values, including those in
    // the same prefill chunk. Repeat after a long-to-short reset.
    for (count, position) in [(513, 500), (129, 100), (33, 30)] {
        let mut probe = |hidden: &[f32]| {
            decoder
                .run_prefill_into_reused_batched(
                    &hidden[..count * width],
                    count,
                    1,
                    544,
                    1_000_000.0,
                    &control,
                )
                .unwrap();
            decoder
                .run_step_reused_batched(
                    &hidden[position * width..(position + 1) * width],
                    &[position],
                    1_000_000.0,
                    544,
                )
                .unwrap()
                .hidden
        };
        let expected = probe(&hidden);
        hidden[(position + 1) * width..count * width].fill(0.0);
        assert_eq!(probe(&hidden), expected);
    }
    // Isolate the chunked GEMM vs incremental GEMV comparison from Q8
    // rounding of every synthetic history row.
    decoder.clear_reuse_for_test();
    decoder
        .set_kv_cache_policy(LlmKvCachePolicy::Default)
        .unwrap();
    let mut reference = Vec::new();
    for (position, row) in hidden.chunks_exact(width).enumerate() {
        let step = decoder
            .run_step_reused_batched(row, &[position], 1_000_000.0, 544)
            .unwrap();
        reference.push(step.hidden);
    }
    for count in [32, 33, 128, 129, 513, 31] {
        let end = count * width;
        let prefix = decoder
            .run_prefill_into_reused_batched(&hidden[..end], count, 1, 544, 1_000_000.0, &control)
            .unwrap();
        let next = decoder
            .run_step_reused_batched(&hidden[end..end + width], &[count], 1_000_000.0, 544)
            .unwrap();
        for (actual, expected) in [
            (prefix.hidden, &reference[count - 1]),
            (next.hidden, &reference[count]),
        ] {
            assert_eq!(actual.len(), width);
            let mut diff = VectorDiffStats::default();
            diff.extend_pairs(&actual, expected);
            assert!(diff.cosine() > 0.999, "prefix {count}: {diff:?}");
        }
    }
}

#[test]
#[ignore = "manual real-pack harness: set OPENASR_QWEN_PREFILL_REAL_PACK to a qwen .oasr model pack"]
fn qwen_llm_seed_only_reset_real_pack_rebuilds_reuse_graph() {
    let runtime_path = qwen_prefill_real_pack_path();
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("valid qwen runtime source");
    let metadata = read_gguf_metadata_from_runtime_source(&runtime_source)
        .expect("read qwen runtime metadata");
    let metadata = qwen_prefill_execution_metadata(&metadata);
    let token_count = qwen_prefill_token_count(metadata).min(8);
    let hidden = deterministic_prefill_hidden(metadata.llm_d_model, token_count);
    let reader =
        GgufTensorDataReader::from_path(runtime_source.path()).expect("qwen tensor reader");
    let projections =
        load_qwen3_llm_attention_projections_from_reader(&reader, metadata).expect("llm layers");
    let serial = run_qwen_serial_prefill(&projections, &runtime_source, metadata, &hidden);
    let seeds_two: [&[LlmLayerKvCacheState]; 2] =
        [&serial.layer_kv_caches, &serial.layer_kv_caches];
    let seeds_one: [&[LlmLayerKvCacheState]; 1] = [&serial.layer_kv_caches];

    let mut decoder = LlmWholeDecoderGraphExecutor::new(
        &projections,
        Some(&runtime_source),
        GgmlCpuGraphConfig::runtime_default().backend,
    )
    .expect("qwen decoder");
    decoder
        .set_kv_cache_policy(LlmKvCachePolicy::Default)
        .expect("pin f32 KV for seed-only reset harness");
    decoder
        .reset_reused_batched_seeded(&seeds_two, 1_000_000.0, token_count)
        .expect("seed-only reset n_seq=2");
    let reuse = decoder.reuse_for_test().expect("reuse graph after n_seq=2");
    assert_eq!(reuse.n_seq, 2);
    assert_eq!(reuse.max_positions, token_count);

    decoder
        .reset_reused_batched_seeded(&seeds_one, 1_000_000.0, token_count)
        .expect("seed-only reset n_seq=1");
    let reuse = decoder.reuse_for_test().expect("reuse graph after n_seq=1");
    assert_eq!(reuse.n_seq, 1);
    assert_eq!(reuse.max_positions, token_count);
}

enum Qwen3AsrPrefillParityMode {
    Whole,
    Chunked { chunk_size: usize },
    Policy,
}

struct Qwen3AsrPrefillParityReport {
    backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    token_count: usize,
    chunk_size: Option<usize>,
    hidden: VectorDiffStats,
    kv: VectorDiffStats,
}

impl Qwen3AsrPrefillParityReport {
    fn assert_finite(&self) {
        eprintln!(
            "qwen real-pack prefill parity backend={:?} token_count={} chunk_size={:?} hidden_max_abs={:.6} hidden_cosine={:.9} kv_max_abs={:.6} kv_cosine={:.9}",
            self.backend,
            self.token_count,
            self.chunk_size,
            self.hidden.max_abs,
            self.hidden.cosine(),
            self.kv.max_abs,
            self.kv.cosine()
        );
        assert!(
            self.hidden.is_finite() && self.kv.is_finite(),
            "qwen prefill parity produced non-finite stats"
        );
    }

    fn assert_close(&self) {
        self.assert_finite();
        assert!(
            self.hidden.max_abs <= 1.0e-3 && self.hidden.cosine() > 0.999,
            "qwen prefill hidden drift too far: max_abs={:.6} cosine={:.9}",
            self.hidden.max_abs,
            self.hidden.cosine()
        );
        assert!(
            self.kv.max_abs <= 1.0e-3 && self.kv.cosine() > 0.999,
            "qwen prefill KV drift too far: max_abs={:.6} cosine={:.9}",
            self.kv.max_abs,
            self.kv.cosine()
        );
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct VectorDiffStats {
    count: usize,
    max_abs: f32,
    dot: f64,
    lhs_norm: f64,
    rhs_norm: f64,
}

impl VectorDiffStats {
    fn push_pair(&mut self, lhs: f32, rhs: f32) {
        assert!(lhs.is_finite(), "lhs diff value is non-finite");
        assert!(rhs.is_finite(), "rhs diff value is non-finite");
        self.count += 1;
        self.max_abs = self.max_abs.max((lhs - rhs).abs());
        self.dot += lhs as f64 * rhs as f64;
        self.lhs_norm += lhs as f64 * lhs as f64;
        self.rhs_norm += rhs as f64 * rhs as f64;
    }

    fn extend_pairs(&mut self, lhs: &[f32], rhs: &[f32]) {
        assert_eq!(lhs.len(), rhs.len(), "diff vector length mismatch");
        for (&lhs, &rhs) in lhs.iter().zip(rhs) {
            self.push_pair(lhs, rhs);
        }
    }

    fn cosine(&self) -> f64 {
        if self.lhs_norm == 0.0 && self.rhs_norm == 0.0 {
            return 1.0;
        }
        self.dot / (self.lhs_norm.sqrt() * self.rhs_norm.sqrt())
    }

    fn is_finite(&self) -> bool {
        self.count > 0
            && self.max_abs.is_finite()
            && self.dot.is_finite()
            && self.lhs_norm.is_finite()
            && self.rhs_norm.is_finite()
            && self.cosine().is_finite()
    }
}

fn run_qwen_real_pack_prefill_parity(
    mode: Qwen3AsrPrefillParityMode,
) -> Qwen3AsrPrefillParityReport {
    let runtime_path = qwen_prefill_real_pack_path();
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("valid qwen runtime source");
    let metadata = read_gguf_metadata_from_runtime_source(&runtime_source)
        .expect("read qwen runtime metadata");
    let metadata = qwen_prefill_execution_metadata(&metadata);
    let token_count = qwen_prefill_token_count(metadata);
    let hidden = deterministic_prefill_hidden(metadata.llm_d_model, token_count);
    let reader =
        GgufTensorDataReader::from_path(runtime_source.path()).expect("qwen tensor reader");
    let projections =
        load_qwen3_llm_attention_projections_from_reader(&reader, metadata).expect("llm layers");

    let serial = run_qwen_serial_prefill(&projections, &runtime_source, metadata, &hidden);
    let mut selected_chunk_size = None;
    let prefill = match mode {
        Qwen3AsrPrefillParityMode::Whole => {
            run_qwen_whole_prefill(&projections, &runtime_source, token_count, &hidden)
        }
        Qwen3AsrPrefillParityMode::Chunked { chunk_size } => {
            selected_chunk_size = Some(chunk_size);
            run_qwen_chunked_prefill(
                &projections,
                &runtime_source,
                metadata,
                token_count,
                chunk_size,
                &hidden,
            )
        }
        Qwen3AsrPrefillParityMode::Policy => {
            let chunk_size =
                qwen_policy_prefill_chunk_size(&projections, &runtime_source, token_count)
                    .expect("qwen policy should return a chunk size for native GQA");
            selected_chunk_size = Some(chunk_size);
            run_qwen_chunked_prefill(
                &projections,
                &runtime_source,
                metadata,
                token_count,
                chunk_size,
                &hidden,
            )
        }
    };

    let hidden_size = metadata.llm_d_model;
    let final_hidden_start = token_count
        .checked_sub(1)
        .and_then(|idx| idx.checked_mul(hidden_size))
        .expect("final hidden offset");
    let final_hidden_end = final_hidden_start
        .checked_add(hidden_size)
        .expect("final hidden end");
    let mut hidden_stats = VectorDiffStats::default();
    hidden_stats.extend_pairs(
        &prefill.hidden[final_hidden_start..final_hidden_end],
        &serial.final_hidden,
    );

    let kv_width = metadata
        .llm_kv_heads
        .checked_mul(metadata.llm_head_dim)
        .expect("kv width");
    let mut kv_stats = VectorDiffStats::default();
    for layer_index in 0..metadata.llm_layers {
        let (prefill_k, prefill_v) = &prefill.layer_kv[layer_index];
        for position in 0..token_count {
            let prefill_row_start = position.checked_mul(kv_width).expect("prefill row start");
            let prefill_row_end = prefill_row_start
                .checked_add(kv_width)
                .expect("prefill row end");
            let serial_key = serial_layer_kv_row(
                &serial.layer_kv_caches[layer_index],
                position,
                kv_width,
                KvRowKind::Key,
            );
            let serial_value = serial_layer_kv_row(
                &serial.layer_kv_caches[layer_index],
                position,
                kv_width,
                KvRowKind::Value,
            );
            kv_stats.extend_pairs(&prefill_k[prefill_row_start..prefill_row_end], &serial_key);
            kv_stats.extend_pairs(
                &prefill_v[prefill_row_start..prefill_row_end],
                &serial_value,
            );
        }
    }

    Qwen3AsrPrefillParityReport {
        backend: GgmlCpuGraphConfig::runtime_default().backend,
        token_count,
        chunk_size: selected_chunk_size,
        hidden: hidden_stats,
        kv: kv_stats,
    }
}

struct Qwen3AsrSerialPrefillOutput {
    final_hidden: Vec<f32>,
    layer_kv_caches: Vec<LlmLayerKvCacheState>,
}

fn run_qwen_serial_prefill(
    projections: &[LlmLayerAttentionProjection],
    runtime_source: &crate::GgmlRuntimeSource,
    metadata: Qwen3AsrExecutionMetadata,
    hidden: &[f32],
) -> Qwen3AsrSerialPrefillOutput {
    let token_count = hidden
        .len()
        .checked_div(metadata.llm_d_model)
        .expect("hidden token count");
    let mut decoder = LlmWholeDecoderGraphExecutor::new(
        projections,
        Some(runtime_source),
        GgmlCpuGraphConfig::runtime_default().backend,
    )
    .expect("serial qwen decoder");
    // Prefill parity compares against f32 host history rows. Pin Default so
    // production Q8 does not silently break the manual harness.
    decoder
        .set_kv_cache_policy(LlmKvCachePolicy::Default)
        .expect("pin f32 KV for prefill parity");
    let mut layer_kv_caches = (0..metadata.llm_layers)
        .map(|_| {
            LlmLayerKvCacheState::new(token_count, metadata.llm_kv_heads, metadata.llm_head_dim)
        })
        .collect::<Vec<_>>();
    let mut final_hidden = Vec::new();
    let kv_width = metadata
        .llm_kv_heads
        .checked_mul(metadata.llm_head_dim)
        .expect("kv width");
    for position in 0..token_count {
        let hidden_start = position
            .checked_mul(metadata.llm_d_model)
            .expect("hidden start");
        let hidden_end = hidden_start
            .checked_add(metadata.llm_d_model)
            .expect("hidden end");
        let step = decoder
            .run_step(
                &hidden[hidden_start..hidden_end],
                position,
                &layer_kv_caches,
                1_000_000.0,
            )
            .expect("serial qwen prefill step");
        for (layer_index, (key, value)) in step.layer_kv.iter().enumerate() {
            assert_eq!(key.len(), kv_width, "serial key width mismatch");
            assert_eq!(value.len(), kv_width, "serial value width mismatch");
            layer_kv_caches[layer_index]
                .write(position, key, value)
                .expect("serial KV write");
        }
        final_hidden = step.hidden;
    }
    Qwen3AsrSerialPrefillOutput {
        final_hidden,
        layer_kv_caches,
    }
}

fn run_qwen_whole_prefill(
    projections: &[LlmLayerAttentionProjection],
    runtime_source: &crate::GgmlRuntimeSource,
    token_count: usize,
    hidden: &[f32],
) -> LlmWholeStepOutput {
    run_qwen_whole_prefill_on_backend(
        projections,
        runtime_source,
        token_count,
        hidden,
        GgmlCpuGraphConfig::runtime_default().backend,
    )
}

fn run_qwen_whole_prefill_on_backend(
    projections: &[LlmLayerAttentionProjection],
    runtime_source: &crate::GgmlRuntimeSource,
    token_count: usize,
    hidden: &[f32],
    backend: crate::ggml_runtime::GgmlCpuGraphBackend,
) -> LlmWholeStepOutput {
    let mut decoder = LlmWholeDecoderGraphExecutor::new(projections, Some(runtime_source), backend)
        .expect("prefill qwen decoder");
    decoder
        .set_kv_cache_policy(LlmKvCachePolicy::Default)
        .expect("pin f32 KV for prefill parity");
    decoder
        .run_prefill(hidden, token_count, 1_000_000.0)
        .expect("qwen whole-prompt prefill")
}

fn qwen_prefill_execution_metadata(
    metadata: &crate::ggml_runtime::GgufMetadata,
) -> Qwen3AsrExecutionMetadata {
    match metadata
        .get_string(crate::arch::GENERAL_ARCHITECTURE_KEY)
        .expect("qwen architecture metadata")
        .trim()
    {
        // Match the GGUF field consumed by the runtime contract. The
        // registry's adapter architecture ID is a different identifier.
        crate::arch::hparams::QWEN3_ARCHITECTURE_VALUE => {
            parse_qwen3_execution_metadata(metadata).expect("parse qwen metadata")
        }
        crate::models::qwen::QWEN3_FORCED_ALIGNER_GGML_ARCHITECTURE_ID => {
            crate::models::qwen::forced_aligner_runtime::parse_forced_aligner_runtime_metadata(
                metadata,
            )
            .expect("parse forced-aligner metadata")
            .as_embedding_execution_metadata()
        }
        architecture => panic!("unsupported qwen prefill architecture '{architecture}'"),
    }
}

fn run_qwen_chunked_prefill(
    projections: &[LlmLayerAttentionProjection],
    runtime_source: &crate::GgmlRuntimeSource,
    metadata: Qwen3AsrExecutionMetadata,
    token_count: usize,
    chunk_size: usize,
    hidden: &[f32],
) -> LlmWholeStepOutput {
    assert!(chunk_size > 0, "chunk size must be positive");
    let mut decoder = LlmWholeDecoderGraphExecutor::new(
        projections,
        Some(runtime_source),
        GgmlCpuGraphConfig::runtime_default().backend,
    )
    .expect("chunked prefill qwen decoder");
    decoder
        .set_kv_cache_policy(LlmKvCachePolicy::Default)
        .expect("pin f32 KV for prefill parity");
    let mut layer_kv_caches = (0..metadata.llm_layers)
        .map(|_| {
            LlmLayerKvCacheState::new(token_count, metadata.llm_kv_heads, metadata.llm_head_dim)
        })
        .collect::<Vec<_>>();
    let kv_width = metadata
        .llm_kv_heads
        .checked_mul(metadata.llm_head_dim)
        .expect("kv width");
    let mut full_hidden = Vec::with_capacity(metadata.llm_d_model * token_count);
    let mut full_layer_kv = (0..metadata.llm_layers)
        .map(|_| {
            (
                Vec::with_capacity(kv_width * token_count),
                Vec::with_capacity(kv_width * token_count),
            )
        })
        .collect::<Vec<_>>();
    let mut position_offset = 0usize;
    while position_offset < token_count {
        let chunk_len = (token_count - position_offset).min(chunk_size);
        let hidden_start = position_offset
            .checked_mul(metadata.llm_d_model)
            .expect("chunk hidden start");
        let hidden_end = hidden_start
            .checked_add(chunk_len * metadata.llm_d_model)
            .expect("chunk hidden end");
        let total_token_count = position_offset
            .checked_add(chunk_len)
            .expect("chunk token span");
        let step = decoder
            .run_prefill_chunk(
                &hidden[hidden_start..hidden_end],
                chunk_len,
                position_offset,
                total_token_count,
                &layer_kv_caches,
                1_000_000.0,
            )
            .expect("chunked qwen prefill");
        full_hidden.extend_from_slice(&step.hidden);
        for (layer_index, (projected_k, projected_v)) in step.layer_kv.iter().enumerate() {
            full_layer_kv[layer_index].0.extend_from_slice(projected_k);
            full_layer_kv[layer_index].1.extend_from_slice(projected_v);
            for chunk_position in 0..chunk_len {
                let row_start = chunk_position
                    .checked_mul(kv_width)
                    .expect("chunk row start");
                let row_end = row_start.checked_add(kv_width).expect("chunk row end");
                layer_kv_caches[layer_index]
                    .write(
                        position_offset + chunk_position,
                        &projected_k[row_start..row_end],
                        &projected_v[row_start..row_end],
                    )
                    .expect("chunked KV write");
            }
        }
        position_offset = total_token_count;
    }
    LlmWholeStepOutput {
        hidden: full_hidden,
        fused_logits: None,
        layer_kv: full_layer_kv,
        build_micros: 0,
        compute_micros: 0,
    }
}

fn qwen_policy_prefill_chunk_size(
    projections: &[LlmLayerAttentionProjection],
    runtime_source: &crate::GgmlRuntimeSource,
    token_count: usize,
) -> Option<usize> {
    let decoder = LlmWholeDecoderGraphExecutor::new(
        projections,
        Some(runtime_source),
        GgmlCpuGraphConfig::runtime_default().backend,
    )
    .expect("policy qwen decoder");
    decoder.safe_multi_query_prefill_chunk_size_for(token_count)
}

#[derive(Clone, Copy)]
enum KvRowKind {
    Key,
    Value,
}

fn serial_layer_kv_row(
    cache: &LlmLayerKvCacheState,
    position: usize,
    kv_width: usize,
    kind: KvRowKind,
) -> Vec<f32> {
    let history = cache.full_history_storage().expect("serial history");
    assert!(position < history.written_positions, "unwritten serial row");
    assert_eq!(history.kv_heads * history.head_dim, kv_width);
    assert!(
        matches!(history.element_type, GgmlKvElementType::F32),
        "serial_layer_kv_row helper is f32-only"
    );
    let storage = match kind {
        KvRowKind::Key => history.keys_f32.expect("f32 keys"),
        KvRowKind::Value => history.values_f32.expect("f32 values"),
    };
    let mut row = Vec::with_capacity(kv_width);
    for kv_head in 0..history.kv_heads {
        let row_start = kv_head
            .checked_mul(history.max_positions)
            .and_then(|base| base.checked_add(position))
            .and_then(|slot| slot.checked_mul(history.head_dim))
            .expect("serial row start");
        let row_end = row_start
            .checked_add(history.head_dim)
            .expect("serial row end");
        row.extend_from_slice(&storage[row_start..row_end]);
    }
    row
}

fn qwen_prefill_real_pack_path() -> PathBuf {
    std::env::var_os(QWEN_PREFILL_REAL_PACK_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!("{QWEN_PREFILL_REAL_PACK_ENV} must point to a qwen .oasr model pack")
        })
}

fn qwen_prefill_token_count(metadata: Qwen3AsrExecutionMetadata) -> usize {
    let requested = std::env::var(QWEN_PREFILL_TOKENS_ENV)
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .filter(|&value| value > 1)
        .unwrap_or(8);
    requested.min(metadata.llm_max_positions).max(2)
}

fn qwen_prefill_chunk_size() -> usize {
    std::env::var(QWEN_PREFILL_CHUNK_TOKENS_ENV)
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(1)
}
