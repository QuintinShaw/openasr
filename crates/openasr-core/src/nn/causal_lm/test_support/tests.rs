use super::super::config::QWEN3_LLM_NATIVE_GQA_ENV;
use super::super::prefill::{
    QWEN3_LLM_DISCRETE_GPU_NONFLASH_PREFILL_QUERY_TOKENS,
    QWEN3_LLM_DISCRETE_GPU_SHORT_PREFILL_QUERY_TOKENS, QWEN3_LLM_GPU_SAFE_PREFILL_QUERY_TOKENS,
};
use super::*;
use std::collections::BTreeMap;

use crate::ggml_runtime::{
    GGML_TYPE_F32, GgmlCpuGraphConfig, GgmlCpuGraphRunner, GgmlDecodeReuseMode,
};

use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

#[test]
fn qwen_production_output_plan_is_full_logits_and_fresh_graph_without_evidence() {
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };
    use crate::ggml_runtime::RequestBackendPreference;

    let exact = |provider| {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::NotExactlyAddressable {
                reason: "qwen output-plan propagation fixture",
            },
        })
    };
    for provider in [
        ExecutionProvider::Cuda,
        ExecutionProvider::Vulkan,
        ExecutionProvider::Hip,
        ExecutionProvider::Metal,
    ] {
        let resolved = ResolvedFamilyRuntimeInput::resolve(
            Some(exact(provider)),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        assert_eq!(resolved.output_plan(), GgmlDecodeOutputPlan::FullLogits);
        assert_eq!(resolved.reuse_mode(), GgmlDecodeReuseMode::FreshGraph);
        assert_eq!(
            resolved.output_contract(),
            crate::ggml_runtime::GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits
        );
        assert!(
            !qwen_llm_uses_resident_kv_graph(resolved),
            "{provider:?} scheduler-off is placement, not resident-KV proof"
        );
        assert_eq!(
            qwen_host_kv_mode_for_resolved_runtime(resolved),
            Qwen3AsrHostKvMode::Materialized,
            "{provider:?} FreshGraph must materialize host KV; empty ResidentOnly owners fail on the growing-graph write path"
        );
    }
    let cpu = ResolvedFamilyRuntimeInput::resolve(
        Some(RequestBackendPreference::CpuOnly),
        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
    );
    assert_eq!(cpu.reuse_mode(), GgmlDecodeReuseMode::FreshGraph);
    assert_eq!(
        qwen_host_kv_mode_for_resolved_runtime(cpu),
        Qwen3AsrHostKvMode::Materialized
    );
}

fn quote_test_layer_names(layer: usize) -> QwenFamilyLlmLayerTensorNames {
    let prefix = format!("quote.blk.{layer}");
    QwenFamilyLlmLayerTensorNames {
        attn_norm_name: format!("{prefix}.attn_norm.weight"),
        attn_q_name: format!("{prefix}.attn_q.weight"),
        attn_k_name: format!("{prefix}.attn_k.weight"),
        attn_v_name: format!("{prefix}.attn_v.weight"),
        attn_output_name: format!("{prefix}.attn_output.weight"),
        q_norm_name: Some(format!("{prefix}.attn_q_norm.weight")),
        k_norm_name: Some(format!("{prefix}.attn_k_norm.weight")),
        q_bias_name: None,
        k_bias_name: None,
        v_bias_name: None,
        ffn_norm_name: format!("{prefix}.ffn_norm.weight"),
        ffn_gate_name: format!("{prefix}.ffn_gate.weight"),
        ffn_up_name: format!("{prefix}.ffn_up.weight"),
        ffn_down_name: format!("{prefix}.ffn_down.weight"),
    }
}

/// The shared host quote is not a paper estimate: it must equal the
/// retained Rust containers produced by the same bound contract's real
/// planner, tail loader, and graph compiler. Construction peak is an upper
/// bound over their actual phase topology and therefore cannot be below
/// the exact retained value.
#[test]
fn bound_decoder_quote_matches_real_materialization_retained_bytes() {
    use crate::models::tensor_binding::project_fixture_tensors;
    use crate::nn::causal_lm::{
        QwenDecoderContractGeometry, QwenDecoderTailTensorNames, QwenDecoderVariant,
        QwenFamilyDecoderProfile, load_qwen_decoder_tail_from_contract,
    };

    let geometry = QwenDecoderContractGeometry {
        n_layers: 2,
        d_model: 16,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 4,
        ffn_dim: 32,
        vocab_size: 64,
    };
    let contract = QwenDecoderContract::bind(
        geometry,
        QwenFamilyDecoderProfile::new(
            QwenDecoderVariant::Qwen3,
            quote_test_layer_names,
            QwenDecoderTailTensorNames {
                output_norm: "quote.output_norm.weight",
                output_weight: Some("quote.output.weight"),
                token_embd: "quote.token_embd.weight",
            },
        ),
    )
    .expect("bind quote-test contract");
    let descriptors = contract
        .runtime_tensor_descriptors()
        .expect("quote-test descriptors");
    let mut spec = TinyGgufFixtureSpec::new(BTreeMap::new());
    for (name, dims) in project_fixture_tensors(&descriptors) {
        spec = spec.with_tensor_shape(name, dims);
    }
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("bound-decoder-quote.oasr");
    write_tiny_gguf_runtime_source(&path, &spec).expect("write quote fixture");
    let preflight =
        crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(&path)
            .expect("preflight quote fixture");
    let reader = GgufTensorDataReader::from_path(&path).expect("quote reader");

    let (quoted_peak, quoted_retained) =
        quoted_qwen_decoder_system_memory_bytes(&reader, &contract, GgmlCpuGraphBackend::Cpu)
            .expect("quote decoder");
    let plan = QwenWholeDecoderPlan::for_qwen_family(&reader, &contract).expect("plan decoder");
    let tail = load_qwen_decoder_tail_from_contract(
        &reader,
        &contract,
        DEFAULT_RMS_NORM_EPSILON,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("load tail");
    let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
        Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
    );
    let graph = compile_qwen_whole_decoder_graph_from_prepared_plan(
        QwenPreparedDecoderGraphCompileRequest {
            plan: &plan,
            preflight: &preflight,
            rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
            fused_logits_head: tail.logits_head.fused_top1_spec(),
            token_embedding: None,
            resolved_runtime,
        },
    )
    .expect("compile graph");
    assert_eq!(graph.resolved_runtime(), resolved_runtime);
    let actual_retained = graph
        .retained_system_memory_bytes()
        .and_then(|bytes| {
            tail.logits_head
                .retained_system_memory_bytes()
                .and_then(|logits| bytes.checked_add(logits).ok_or("retained overflow".into()))
        })
        .and_then(|bytes| {
            tail.token_embedding
                .retained_system_memory_bytes()
                .and_then(|embedding| {
                    bytes
                        .checked_add(embedding)
                        .ok_or_else(|| "retained overflow".to_string())
                })
        })
        .expect("measure retained decoder");
    assert_eq!(quoted_retained, actual_retained);
    assert!(quoted_peak >= quoted_retained);
}

fn qwen2_scheduler_parity_layer_names(layer: usize) -> QwenFamilyLlmLayerTensorNames {
    let prefix = format!("qwen2-parity.blk.{layer}");
    QwenFamilyLlmLayerTensorNames {
        attn_norm_name: format!("{prefix}.attn_norm.weight"),
        attn_q_name: format!("{prefix}.attn_q.weight"),
        attn_k_name: format!("{prefix}.attn_k.weight"),
        attn_v_name: format!("{prefix}.attn_v.weight"),
        attn_output_name: format!("{prefix}.attn_output.weight"),
        q_norm_name: None,
        k_norm_name: None,
        q_bias_name: Some(format!("{prefix}.attn_q.bias")),
        k_bias_name: Some(format!("{prefix}.attn_k.bias")),
        v_bias_name: Some(format!("{prefix}.attn_v.bias")),
        ffn_norm_name: format!("{prefix}.ffn_norm.weight"),
        ffn_gate_name: format!("{prefix}.ffn_gate.weight"),
        ffn_up_name: format!("{prefix}.ffn_up.weight"),
        ffn_down_name: format!("{prefix}.ffn_down.weight"),
    }
}

fn run_qwen2_scheduler_parity_fixture(
    preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
    contract: &QwenDecoderContract,
    use_scheduler: bool,
    hidden: &[f32],
    token_count: usize,
) -> Qwen3AsrLlmWholeStepOutput {
    crate::test_process_env::with_test_process_env(
        [
            ("OPENASR_GGML_BACKEND", Some("cpu".into())),
            (
                "OPENASR_GGML_USE_SCHEDULER",
                Some(if use_scheduler { "1" } else { "0" }.into()),
            ),
        ],
        || {
            let reader = GgufTensorDataReader::from_runtime_source(preflight.runtime_source())
                .expect("qwen2 parity reader");
            let plan = QwenWholeDecoderPlan::for_qwen_family(&reader, contract)
                .expect("qwen2 parity plan");
            let mut executor = compile_qwen_whole_decoder_graph_from_prepared_plan(
                QwenPreparedDecoderGraphCompileRequest {
                    plan: &plan,
                    preflight,
                    rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
                    fused_logits_head: None,
                    token_embedding: None,
                    resolved_runtime: ResolvedFamilyRuntimeInput::resolve(
                        Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
                    ),
                },
            )
            .expect("qwen2 parity executor");
            executor
                .run_prefill(hidden, token_count, 1_000_000.0)
                .expect("qwen2 parity prefill")
        },
    )
}

#[test]
fn qwen2_materialized_prefill_matches_with_and_without_scheduler() {
    use crate::models::tensor_binding::project_fixture_tensors;
    use crate::nn::causal_lm::{
        QwenDecoderTailTensorNames, QwenDecoderVariant, QwenFamilyDecoderProfile,
    };

    const LAYERS: usize = 4;
    const D_MODEL: usize = 64;
    const TOKEN_COUNT: usize = 48;
    let geometry = QwenDecoderContractGeometry {
        n_layers: LAYERS,
        d_model: D_MODEL,
        n_heads: 8,
        n_kv_heads: 4,
        head_dim: 8,
        ffn_dim: 128,
        vocab_size: 96,
    };
    let contract = QwenDecoderContract::bind(
        geometry,
        QwenFamilyDecoderProfile::new(
            QwenDecoderVariant::Qwen2,
            qwen2_scheduler_parity_layer_names,
            QwenDecoderTailTensorNames {
                output_norm: "qwen2-parity.output_norm.weight",
                output_weight: Some("qwen2-parity.output.weight"),
                token_embd: "qwen2-parity.token_embd.weight",
            },
        ),
    )
    .expect("bind qwen2 scheduler parity contract");
    let descriptors = contract
        .runtime_tensor_descriptors()
        .expect("qwen2 scheduler parity descriptors");
    let mut spec = TinyGgufFixtureSpec::new(BTreeMap::new()).without_tensor("fixture.tensor");
    for (name, dims) in project_fixture_tensors(&descriptors) {
        spec = spec.with_tensor_shape(name, dims);
    }
    let temp = tempfile::tempdir().expect("qwen2 scheduler parity tempdir");
    let path = temp.path().join("qwen2-scheduler-parity.oasr");
    write_tiny_gguf_runtime_source(&path, &spec).expect("write qwen2 parity fixture");
    let preflight =
        crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(&path)
            .expect("qwen2 parity preflight");
    let hidden = deterministic_prefill_hidden(D_MODEL, TOKEN_COUNT);

    let direct =
        run_qwen2_scheduler_parity_fixture(&preflight, &contract, false, &hidden, TOKEN_COUNT);
    let scheduled =
        run_qwen2_scheduler_parity_fixture(&preflight, &contract, true, &hidden, TOKEN_COUNT);

    assert_qwen2_scheduler_vectors_close("hidden", &scheduled.hidden, &direct.hidden);
    assert_eq!(scheduled.layer_kv.len(), direct.layer_kv.len());
    for (layer, ((scheduled_k, scheduled_v), (direct_k, direct_v))) in
        scheduled.layer_kv.iter().zip(&direct.layer_kv).enumerate()
    {
        assert_qwen2_scheduler_vectors_close(&format!("layer {layer} K"), scheduled_k, direct_k);
        assert_qwen2_scheduler_vectors_close(&format!("layer {layer} V"), scheduled_v, direct_v);
    }
}

#[test]
fn resident_prefill_masks_use_absolute_positions_across_chunks_and_tail() {
    let capacity = 4096;
    for (offset, width) in [(0, 32), (32, 128), (384, 21), (4095, 1)] {
        let positions = (offset..offset + width).collect::<Vec<_>>();
        let mask =
            build_fixed_kv_attention_mask_bits_for_query_rows(capacity, width, 1, &positions)
                .unwrap();
        assert_eq!(mask.len(), capacity * width);
        for (row, position) in mask.chunks_exact(capacity).zip(positions) {
            assert!(row[..=position].iter().all(|&bit| bit == 0));
            assert!(row[position + 1..].iter().all(|&bit| bit == 0xfc00));
        }
    }
}

#[test]
fn resident_prefill_chunk_preserves_each_sequence_token_span() {
    const D_MODEL: usize = 2;
    for n_seq in [2, 3] {
        for token_count in [1, 255, 256, 257, 513] {
            let values = (0..n_seq * token_count * D_MODEL)
                .map(|value| value as f32)
                .collect::<Vec<_>>();
            for position_offset in (0..token_count).step_by(256) {
                let chunk_tokens = (token_count - position_offset).min(256);
                let actual = Qwen3AsrLlmWholeDecoderGraphExecutor::sequence_major_prefill_chunk(
                    &values,
                    token_count,
                    n_seq,
                    D_MODEL,
                    position_offset,
                    chunk_tokens,
                )
                .expect("valid sequence-major chunk");
                let expected = (0..n_seq)
                    .flat_map(|sequence_index| {
                        let start = (sequence_index * token_count + position_offset) * D_MODEL;
                        values[start..start + chunk_tokens * D_MODEL]
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual, expected,
                    "n_seq={n_seq}, token_count={token_count}, offset={position_offset}"
                );
            }
        }
    }
}

#[test]
fn qwen_llm_native_gqa_default_is_on_for_cpu_metal_off_for_gpu() {
    assert!(qwen_llm_native_gqa_default_for_backend(
        GgmlCpuGraphBackend::Cpu
    ));
    assert!(qwen_llm_native_gqa_default_for_backend(
        GgmlCpuGraphBackend::Metal
    ));
    // The discrete-GPU lane (HIP/CUDA/Vulkan) mis-computes native GQA on
    // RDNA4 (gfx1200), so it must default off.
    assert!(!qwen_llm_native_gqa_default_for_backend(
        GgmlCpuGraphBackend::Gpu
    ));
}

#[test]
fn qwen_llm_native_gqa_uses_backend_default_when_env_unset() {
    assert!(qwen_llm_native_gqa_enabled(
        None,
        GgmlNativeGqaCapability::Validated
    ));
    assert!(qwen_llm_native_gqa_enabled(
        Some("native"),
        GgmlNativeGqaCapability::Validated
    ));
    assert!(!qwen_llm_native_gqa_enabled(
        None,
        GgmlNativeGqaCapability::Unsupported
    ));
    assert!(!qwen_llm_native_gqa_enabled(
        Some("maybe"),
        GgmlNativeGqaCapability::Unsupported
    ));
}

#[test]
fn qwen_llm_gpu_prefill_chunk_policy_widens_discrete_gpu_backends() {
    for backend_name in ["HIP0", "ROCm0", "CUDA0", "cuda:0", "Vulkan0", "NVIDIA"] {
        let capabilities = crate::ggml_runtime::GgmlBackendCapabilities::from_backend_for_test(
            GgmlCpuGraphBackend::Gpu,
            backend_name,
        );
        assert_eq!(
            qwen_llm_safe_gpu_prefill_query_tokens_for_backend(capabilities, 8),
            QWEN3_LLM_DISCRETE_GPU_SHORT_PREFILL_QUERY_TOKENS,
            "backend_name={backend_name} short prompt"
        );
        assert_eq!(
            qwen_llm_safe_gpu_prefill_query_tokens_for_backend(capabilities, 32),
            QWEN3_LLM_DISCRETE_GPU_SHORT_PREFILL_QUERY_TOKENS,
            "backend_name={backend_name} flash-tile boundary"
        );
        assert_eq!(
            qwen_llm_safe_gpu_prefill_query_tokens_for_backend(capabilities, 33),
            QWEN3_LLM_DISCRETE_GPU_NONFLASH_PREFILL_QUERY_TOKENS,
            "backend_name={backend_name} non-flash window"
        );
        assert_eq!(
            qwen_llm_safe_gpu_prefill_query_tokens_for_backend(capabilities, 128),
            QWEN3_LLM_DISCRETE_GPU_NONFLASH_PREFILL_QUERY_TOKENS,
            "backend_name={backend_name} long prompt"
        );
    }
    // Metal / unknown names stay on the conservative single-query host
    // width; Metal bulk prefill goes through resident reuse instead.
    for backend_name in ["Metal", "GPU", ""] {
        let capabilities = crate::ggml_runtime::GgmlBackendCapabilities::from_backend_for_test(
            GgmlCpuGraphBackend::Gpu,
            backend_name,
        );
        for token_count in [8, 32, 128] {
            assert_eq!(
                qwen_llm_safe_gpu_prefill_query_tokens_for_backend(capabilities, token_count),
                QWEN3_LLM_GPU_SAFE_PREFILL_QUERY_TOKENS,
                "backend_name={backend_name} token_count={token_count}"
            );
        }
    }
}

#[test]
fn qwen_llm_prefill_flash_policy_is_fail_closed_on_discrete_gpu() {
    // Wide multi-query + long KV must never select flash on discrete GPU.
    assert!(qwen_llm_prefill_uses_flash_attention_for_backend(
        GgmlCpuGraphBackend::Gpu,
        /*token_count=*/ 1,
        /*kv_span=*/ 128
    ));
    assert!(qwen_llm_prefill_uses_flash_attention_for_backend(
        GgmlCpuGraphBackend::Gpu,
        /*token_count=*/ 2,
        /*kv_span=*/ 128
    ));
    assert!(qwen_llm_prefill_uses_flash_attention_for_backend(
        GgmlCpuGraphBackend::Gpu,
        /*token_count=*/ 8,
        /*kv_span=*/ 32
    ));
    assert!(!qwen_llm_prefill_uses_flash_attention_for_backend(
        GgmlCpuGraphBackend::Gpu,
        /*token_count=*/ 8,
        /*kv_span=*/ 33
    ));
    assert!(!qwen_llm_prefill_uses_flash_attention_for_backend(
        GgmlCpuGraphBackend::Gpu,
        /*token_count=*/ 256,
        /*kv_span=*/ 512
    ));
    // Metal/CPU remain flash-trusted past the discrete-GPU fail-closed window.
    assert!(qwen_llm_prefill_uses_flash_attention_for_backend(
        GgmlCpuGraphBackend::Metal,
        /*token_count=*/ 256,
        /*kv_span=*/ 512
    ));
    assert!(qwen_llm_prefill_uses_flash_attention_for_backend(
        GgmlCpuGraphBackend::Cpu,
        /*token_count=*/ 256,
        /*kv_span=*/ 512
    ));
}

#[test]
fn even_prefill_chunk_len_trims_odd_multi_token_widths() {
    // Even widths and width 1 pass through untouched.
    assert_eq!(even_prefill_chunk_len(64, 8), 8);
    assert_eq!(even_prefill_chunk_len(6, 8), 6);
    assert_eq!(even_prefill_chunk_len(2, 8), 2);
    assert_eq!(even_prefill_chunk_len(1, 8), 1);
    // Odd widths > 1 are trimmed by one token so the chunk stays on the
    // fast even-width HIP kernels; the leftover token runs as width 1.
    assert_eq!(even_prefill_chunk_len(7, 8), 6);
    assert_eq!(even_prefill_chunk_len(5, 8), 4);
    assert_eq!(even_prefill_chunk_len(3, 8), 2);
    // The cap applies before the evenness trim.
    assert_eq!(even_prefill_chunk_len(65, 8), 8);
    assert_eq!(even_prefill_chunk_len(9, 7), 6);
}

#[test]
fn qwen_llm_native_gqa_env_can_disable_but_not_promote() {
    assert!(!qwen_llm_native_gqa_enabled(
        Some("0"),
        GgmlNativeGqaCapability::Validated
    ));
    assert!(!qwen_llm_native_gqa_enabled(
        Some("false"),
        GgmlNativeGqaCapability::Validated
    ));
    for raw in [Some("1"), Some("true"), None] {
        assert!(!qwen_llm_native_gqa_enabled(
            raw,
            GgmlNativeGqaCapability::Unsupported
        ));
    }
    crate::test_process_env::with_test_process_env(
        [(
            QWEN3_LLM_NATIVE_GQA_ENV,
            Some(std::ffi::OsString::from("0")),
        )],
        || {
            assert_eq!(
                qwen_llm_effective_native_gqa_capability(GgmlNativeGqaCapability::Validated),
                GgmlNativeGqaCapability::Unsupported
            );
        },
    );
}

#[test]
fn qwen_llm_stack_config_never_promotes_multi_sequence_native_gqa() {
    let dims = Qwen3AsrLlmDecodeDims {
        d_model: 8,
        q_width: 8,
        k_width: 4,
        v_width: 4,
        head_dim: 4,
        q_heads: 2,
        kv_heads: 1,
    };
    let rope = GgmlRopeExtParams::qwen_neox(4, 8, 1_000_000.0).expect("rope");
    let config = qwen_llm_stack_config(
        dims,
        rope,
        false,
        DEFAULT_RMS_NORM_EPSILON,
        1,
        2,
        true,
        GgmlFlashAttentionPrecision::Default,
        LlmKvCacheSpec::DEFAULT,
        false,
    );
    assert!(!config.use_native_gqa);
}

#[test]
fn fused_logits_top1_selects_first_token_on_equal_logit_tie() {
    let config = GgmlCpuGraphConfig::default();
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(config.context_bytes)
        .expect("static arena should allocate");
    let dims = Qwen3AsrLlmDecodeDims {
        d_model: 2,
        q_width: 2,
        k_width: 2,
        v_width: 2,
        head_dim: 2,
        q_heads: 1,
        kv_heads: 1,
    };
    let output_weight_values = [
        0.1_f32, 0.0, //
        0.3, 0.0, //
        0.3, 0.0,
    ];
    let output_weight_bytes = output_weight_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let spec = Qwen3AsrLlmFusedLogitsHeadSpec {
        can_bind_token_embedding: false,
        d_model: 2,
        vocab_size: 3,
        rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
        output_norm_weight: &[1.0, 1.0],
        output_weight_tensor_name: "synthetic.output.weight",
        output_weight_ggml_type: GGML_TYPE_F32,
        output_weight_dims: &[2, 3],
        output_weight_bytes: &output_weight_bytes,
    };
    let handles = allocate_fused_logits_head_tensors(&mut arena, None, dims, &spec)
        .expect("fused logits handles should allocate");
    upload_fused_logits_head_weights(&mut arena, &handles, &spec)
        .expect("fused logits weights should upload");

    let mut graph = runner.start_graph();
    let state = graph
        .new_tensor_2d_f32(2, 1, "synthetic_state")
        .expect("state tensor should allocate");
    graph.set_input(state).expect("state should be input");
    let top1 = build_fused_logits_top1(&arena, &handles, &mut graph, state, 1)
        .expect("fused top1 should build");
    graph.set_output(top1).expect("top1 should be output");
    graph
        .set_f32_slice(state, &[1.0, 0.0], "synthetic_state")
        .expect("state should upload");

    let reversed_top1 = graph
        .compute_output_i32(top1, 1)
        .expect("fused top1 should compute");
    let token_id = validate_fused_top1_token_id(reversed_top1[0], spec.vocab_size)
        .expect("top1 should map to a valid token");
    assert_eq!(token_id, 1);
}

/// Pin the correctness contract every fused-top1 family (moss, and now
/// qwen/mimo/firered-llm) rides: the device-graph argmax must select the
/// exact token a host full-vocab logits row would (RMSNorm -> norm-weight
/// mul -> [d_model x vocab] projection -> first-max argmax), across many
/// deterministic pseudo-random hidden rows. The host reference below is
/// computed independently in-test, mirroring
/// `logits_head::Qwen3AsrLlmLogitsHead`'s `VocabHidden` fallback math.
#[test]
fn fused_logits_top1_matches_host_logits_argmax_over_many_hiddens() {
    const D_MODEL: usize = 8;
    const VOCAB: usize = 17;
    fn deterministic_f32_vec(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as u32 & 0x00FF_FFFF) as f32 / 16_777_216.0;
            out.push(unit * 2.0 - 1.0);
        }
        out
    }
    let output_weight_values = deterministic_f32_vec(0xF0_5ED0, D_MODEL * VOCAB);
    let output_norm_weight = deterministic_f32_vec(0x00BA_D001, D_MODEL);
    let output_weight_bytes = output_weight_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let config = GgmlCpuGraphConfig::default();
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(config.context_bytes)
        .expect("static arena should allocate");
    let dims = Qwen3AsrLlmDecodeDims {
        d_model: D_MODEL,
        q_width: D_MODEL,
        k_width: D_MODEL,
        v_width: D_MODEL,
        head_dim: D_MODEL,
        q_heads: 1,
        kv_heads: 1,
    };
    let spec = Qwen3AsrLlmFusedLogitsHeadSpec {
        can_bind_token_embedding: false,
        d_model: D_MODEL,
        vocab_size: VOCAB,
        rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
        output_norm_weight: &output_norm_weight,
        output_weight_tensor_name: "synthetic.output.weight",
        output_weight_ggml_type: GGML_TYPE_F32,
        output_weight_dims: &[D_MODEL, VOCAB],
        output_weight_bytes: &output_weight_bytes,
    };
    let handles = allocate_fused_logits_head_tensors(&mut arena, None, dims, &spec)
        .expect("fused logits handles should allocate");
    upload_fused_logits_head_weights(&mut arena, &handles, &spec)
        .expect("fused logits weights should upload");

    for case in 0..32u64 {
        let hidden = deterministic_f32_vec(0x41D_0000 + case, D_MODEL);

        // Independent host reference: RMSNorm + norm-weight mul +
        // [d_model, vocab] matvec + first-max argmax.
        let mut sum_squares = 0.0_f32;
        for value in &hidden {
            sum_squares += value * value;
        }
        let inv_rms = (sum_squares / D_MODEL as f32 + DEFAULT_RMS_NORM_EPSILON)
            .sqrt()
            .recip();
        let mut host_best_token = 0usize;
        let mut host_best_logit = f32::NEG_INFINITY;
        for vocab_index in 0..VOCAB {
            let row = &output_weight_values[vocab_index * D_MODEL..(vocab_index + 1) * D_MODEL];
            let mut logit = 0.0_f32;
            for hidden_index in 0..D_MODEL {
                logit += hidden[hidden_index]
                    * inv_rms
                    * output_norm_weight[hidden_index]
                    * row[hidden_index];
            }
            if logit > host_best_logit {
                host_best_logit = logit;
                host_best_token = vocab_index;
            }
        }

        let mut graph = runner.start_graph();
        let state = graph
            .new_tensor_2d_f32(D_MODEL, 1, "synthetic_state")
            .expect("state tensor should allocate");
        graph.set_input(state).expect("state should be input");
        let top1 = build_fused_logits_top1(&arena, &handles, &mut graph, state, 1)
            .expect("fused top1 should build");
        graph.set_output(top1).expect("top1 should be output");
        graph
            .set_f32_slice(state, &hidden, "synthetic_state")
            .expect("state should upload");
        let reversed_top1 = graph
            .compute_output_i32(top1, 1)
            .expect("fused top1 should compute");
        let fused_token = validate_fused_top1_token_id(reversed_top1[0], VOCAB)
            .expect("top1 should map to a valid token");
        assert_eq!(
            fused_token as usize, host_best_token,
            "fused device argmax diverged from host full-vocab argmax for case {case}"
        );
    }
}

#[test]
#[should_panic(expected = "vocab-hidden fused logits handles should allocate")]
fn fused_logits_top1_rejects_vocab_hidden_output_layout() {
    let config = GgmlCpuGraphConfig::default();
    let mut runner = GgmlCpuGraphRunner::new(config).expect("cpu graph runner should initialize");
    let mut arena = runner
        .start_static_tensor_arena(config.context_bytes)
        .expect("static arena should allocate");
    let dims = Qwen3AsrLlmDecodeDims {
        d_model: 2,
        q_width: 2,
        k_width: 2,
        v_width: 2,
        head_dim: 2,
        q_heads: 1,
        kv_heads: 1,
    };
    // Physical [vocab, hidden] storage for the logical [hidden, vocab]
    // projection used by the ordinary logits path.
    let output_weight_bytes = [0.1_f32, 0.3, 0.3, 0.0, 0.0, 0.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let spec = Qwen3AsrLlmFusedLogitsHeadSpec {
        can_bind_token_embedding: false,
        d_model: 2,
        vocab_size: 3,
        rms_norm_epsilon: DEFAULT_RMS_NORM_EPSILON,
        output_norm_weight: &[1.0, 1.0],
        output_weight_tensor_name: "synthetic.output.weight",
        output_weight_ggml_type: GGML_TYPE_F32,
        output_weight_dims: &[3, 2],
        output_weight_bytes: &output_weight_bytes,
    };
    let handles = allocate_fused_logits_head_tensors(&mut arena, None, dims, &spec)
        .expect("vocab-hidden fused logits handles should allocate");
    upload_fused_logits_head_weights(&mut arena, &handles, &spec)
        .expect("vocab-hidden fused logits weights should upload");
    let mut graph = runner.start_graph();
    let state = graph
        .new_tensor_2d_f32(2, 1, "synthetic_state")
        .expect("state");
    graph.set_input(state).expect("state input");
    let top1 = build_fused_logits_top1(&arena, &handles, &mut graph, state, 1)
        .expect("vocab-hidden fused top1 should build");
    graph.set_output(top1).expect("top1 output");
    graph
        .set_f32_slice(state, &[1.0, 0.0], "synthetic_state")
        .expect("state upload");
    let reversed = graph.compute_output_i32(top1, 1).expect("top1 compute");
    assert_eq!(
        validate_fused_top1_token_id(reversed[0], spec.vocab_size).expect("top1 token"),
        1
    );
}

#[test]
fn dense_projection_accepts_both_matrix_layouts() {
    let input_by_output = DenseProjectionWeight::from_tensor(
        "blk.0.attn_q.weight",
        &[2, 3],
        vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0,
        ],
        2,
    )
    .expect("input-by-output");
    let output_by_input = DenseProjectionWeight::from_tensor(
        "blk.0.attn_q.weight",
        &[3, 2],
        vec![
            1.0, 3.0, 5.0, //
            2.0, 4.0, 6.0,
        ],
        2,
    )
    .expect("output-by-input");

    let input = vec![2.0, 3.0];
    let lhs = input_by_output
        .project_row(&input, "blk.0.attn_q.weight")
        .expect("lhs");
    let rhs = output_by_input
        .project_row(&input, "blk.0.attn_q.weight")
        .expect("rhs");
    assert_eq!(lhs, rhs);
}

#[test]
fn fused_qkv_projection_weight_concatenates_f32_payloads() {
    let q_weight = DenseProjectionWeight {
        input_width: 2,
        output_width: 2,
        values: vec![1.0, 2.0, 3.0, 4.0],
        layout: DenseProjectionLayout::OutputByInput,
        raw_ggml: None,
    };
    let k_weight = DenseProjectionWeight {
        input_width: 2,
        output_width: 1,
        values: vec![5.0, 6.0],
        layout: DenseProjectionLayout::OutputByInput,
        raw_ggml: None,
    };
    let v_weight = DenseProjectionWeight {
        input_width: 2,
        output_width: 1,
        values: vec![7.0, 8.0],
        layout: DenseProjectionLayout::OutputByInput,
        raw_ggml: None,
    };

    let fused = FusedQkvProjectionWeight::new(&q_weight, &k_weight, &v_weight)
        .expect("fused qkv")
        .expect("available");
    assert_eq!(fused.input_width, 2);
    assert_eq!(fused.output_width, 4);
    assert!(fused.raw_ggml.is_none());
    assert_eq!(
        fused.values.expect("f32 fused payload"),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
}

#[test]
fn fused_qkv_projection_weight_concatenates_raw_ggml_payloads() {
    let q_weight = DenseProjectionWeight {
        input_width: 2,
        output_width: 2,
        values: vec![0.0; 4],
        layout: DenseProjectionLayout::OutputByInput,
        raw_ggml: Some(OwnedGgmlProjectionWeight {
            ggml_type: GGML_TYPE_F32,
            dims: vec![2, 2],
            bytes: vec![1, 2, 3, 4, 5, 6, 7, 8],
        }),
    };
    let k_weight = DenseProjectionWeight {
        input_width: 2,
        output_width: 1,
        values: vec![0.0; 2],
        layout: DenseProjectionLayout::OutputByInput,
        raw_ggml: Some(OwnedGgmlProjectionWeight {
            ggml_type: GGML_TYPE_F32,
            dims: vec![2, 1],
            bytes: vec![9, 10, 11, 12],
        }),
    };
    let v_weight = DenseProjectionWeight {
        input_width: 2,
        output_width: 1,
        values: vec![0.0; 2],
        layout: DenseProjectionLayout::OutputByInput,
        raw_ggml: Some(OwnedGgmlProjectionWeight {
            ggml_type: GGML_TYPE_F32,
            dims: vec![2, 1],
            bytes: vec![13, 14, 15, 16],
        }),
    };

    let fused = FusedQkvProjectionWeight::new(&q_weight, &k_weight, &v_weight)
        .expect("fused qkv")
        .expect("available");
    let raw = fused.raw_ggml.expect("raw fused payload");
    assert_eq!(raw.ggml_type, GGML_TYPE_F32);
    assert_eq!(raw.dims, vec![2, 4]);
    assert_eq!(
        raw.bytes,
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );
    assert!(fused.values.is_none());
}

#[test]
fn qwen_batched_resident_kv_seed_packs_sequence_planes() {
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut resident = allocate_zeroed_llm_resident_kv_arena(
        &runner,
        1,
        2,
        3,
        1,
        2,
        "test_qwen_seed_kv",
        LlmKvCacheSpec::DEFAULT,
    )
    .expect("resident kv arena should allocate");
    // Host planes follow each request's logical bound and may be narrower
    // than the shared resident span.
    let mut seq0 = Qwen3AsrLayerKvCacheState::new(2, 1, 2);
    seq0.write(0, &[1.0, 2.0], &[10.0, 20.0])
        .expect("seq0 row0");
    seq0.write(1, &[3.0, 4.0], &[30.0, 40.0])
        .expect("seq0 row1");
    let mut seq1 = Qwen3AsrLayerKvCacheState::new(1, 1, 2);
    seq1.write(0, &[5.0, 6.0], &[50.0, 60.0])
        .expect("seq1 row0");
    let seq0_layers = vec![seq0];
    let seq1_layers = vec![seq1];
    let seeds: [&[Qwen3AsrLayerKvCacheState]; 2] = [&seq0_layers, &seq1_layers];

    seed_qwen_batched_resident_kv_arena(
        &mut resident,
        2,
        3,
        1,
        &[2, 1],
        &seeds,
        LlmKvCacheSpec::DEFAULT.resident,
    )
    .expect("seed should upload");

    let layer = resident.layers[0];
    let key_values = resident
        .arena
        .read_f16_bits_slice(layer.key, 12)
        .expect("seeded key tensor should read back");
    let value_values = resident
        .arena
        .read_f16_bits_slice(layer.value, 12)
        .expect("seeded value tensor should read back");
    // Every expected value is exactly representable in f16, so the seeded
    // bits must equal the converted expectation bit-for-bit.
    assert_eq!(
        key_values,
        f32_slice_to_f16_bits(&[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0])
    );
    assert_eq!(
        value_values,
        f32_slice_to_f16_bits(&[
            10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 50.0, 60.0, 0.0, 0.0, 0.0, 0.0
        ])
    );
}

#[test]
fn qwen_batched_resident_kv_slot_seed_and_zero_touch_one_plane() {
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut resident = allocate_zeroed_llm_resident_kv_arena(
        &runner,
        1,
        2,
        3,
        1,
        2,
        "test_qwen_slot_seed_kv",
        LlmKvCacheSpec::DEFAULT,
    )
    .expect("resident kv arena should allocate");
    // The active slot's logical host plane is narrower than the stable
    // three-position resident plane.
    let mut seq1 = Qwen3AsrLayerKvCacheState::new(2, 1, 2);
    seq1.write(0, &[1.0, 2.0], &[10.0, 20.0])
        .expect("seq1 row0");
    seq1.write(1, &[3.0, 4.0], &[30.0, 40.0])
        .expect("seq1 row1");
    let seq1_layers = vec![seq1];

    seed_qwen_batched_resident_kv_slot(
        &mut resident,
        2,
        3,
        1,
        1,
        2,
        &seq1_layers,
        LlmKvCacheSpec::DEFAULT.resident,
    )
    .expect("slot seed should upload");

    let layer = resident.layers[0];
    let key_values = resident
        .arena
        .read_f16_bits_slice(layer.key, 12)
        .expect("seeded key tensor should read back");
    let value_values = resident
        .arena
        .read_f16_bits_slice(layer.value, 12)
        .expect("seeded value tensor should read back");
    assert_eq!(
        key_values,
        f32_slice_to_f16_bits(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0])
    );
    assert_eq!(
        value_values,
        f32_slice_to_f16_bits(&[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 0.0, 0.0
        ])
    );

    assert!(resident.clear_slot(2).is_err());
    resident.clear_slot(1).expect("slot zero should upload");
    let key_values = resident
        .arena
        .read_f16_bits_slice(layer.key, 12)
        .expect("zeroed key tensor should read back");
    let value_values = resident
        .arena
        .read_f16_bits_slice(layer.value, 12)
        .expect("zeroed value tensor should read back");
    assert_eq!(key_values, vec![0_u16; 12]);
    assert_eq!(value_values, vec![0_u16; 12]);
}

#[test]
fn qwen_batched_resident_kv_q8_seed_checks_prefix_before_slot_upload() {
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
    let spec = LlmKvCacheSpec::Q8_0;
    let mut resident =
        allocate_zeroed_llm_resident_kv_arena(&runner, 1, 32, 3, 2, 2, "test_qwen_q8_seed", spec)
            .unwrap();
    let mut cache = Qwen3AsrLayerKvCacheState::new_with_element_type(2, 2, 32, spec.host).unwrap();
    cache.write(0, &[1.0; 64], &[2.0; 64]).unwrap();
    let layers = [cache];
    seed_qwen_batched_resident_kv_arena(
        &mut resident,
        32,
        3,
        2,
        &[1, 1],
        &[&layers, &layers],
        spec.resident,
    )
    .unwrap();
    seed_qwen_batched_resident_kv_slot(&mut resident, 32, 3, 2, 1, 1, &layers, spec.resident)
        .unwrap();
    assert_eq!(
        seed_qwen_batched_resident_kv_slot(&mut resident, 32, 3, 2, 1, 2, &layers, spec.resident),
        Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "batched resident KV q8 slot seed written prefix mismatch"
        })
    );
}

#[test]
fn qwen_batched_resident_kv_seed_rejects_prefix_mismatch() {
    let runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default())
        .expect("cpu graph runner should initialize");
    let mut resident = allocate_zeroed_llm_resident_kv_arena(
        &runner,
        1,
        2,
        3,
        1,
        1,
        "test_qwen_seed_kv",
        LlmKvCacheSpec::DEFAULT,
    )
    .expect("resident kv arena should allocate");
    let mut seq0 = Qwen3AsrLayerKvCacheState::new(3, 1, 2);
    seq0.write(0, &[1.0, 2.0], &[10.0, 20.0])
        .expect("seq0 row0");
    let seq0_layers = vec![seq0];
    let seeds: [&[Qwen3AsrLayerKvCacheState]; 1] = [&seq0_layers];

    let error = seed_qwen_batched_resident_kv_arena(
        &mut resident,
        2,
        3,
        1,
        &[2],
        &seeds,
        LlmKvCacheSpec::DEFAULT.resident,
    )
    .expect_err("prefix mismatch must fail closed");
    assert!(matches!(
        error,
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "batched resident KV seed written prefix mismatch"
        }
    ));
}

#[test]
fn qwen_batched_seed_written_prefix_lengths_reads_matching_layers() {
    let mut seq0_layer0 = Qwen3AsrLayerKvCacheState::new(4, 1, 2);
    seq0_layer0
        .write(0, &[1.0, 2.0], &[10.0, 20.0])
        .expect("seq0 layer0 row0");
    seq0_layer0
        .write(1, &[3.0, 4.0], &[30.0, 40.0])
        .expect("seq0 layer0 row1");
    let mut seq0_layer1 = Qwen3AsrLayerKvCacheState::new(4, 1, 2);
    seq0_layer1
        .write(0, &[5.0, 6.0], &[50.0, 60.0])
        .expect("seq0 layer1 row0");
    seq0_layer1
        .write(1, &[7.0, 8.0], &[70.0, 80.0])
        .expect("seq0 layer1 row1");
    let mut seq1_layer0 = Qwen3AsrLayerKvCacheState::new(4, 1, 2);
    seq1_layer0
        .write(0, &[9.0, 10.0], &[90.0, 100.0])
        .expect("seq1 layer0 row0");
    let mut seq1_layer1 = Qwen3AsrLayerKvCacheState::new(4, 1, 2);
    seq1_layer1
        .write(0, &[11.0, 12.0], &[110.0, 120.0])
        .expect("seq1 layer1 row0");
    let seq0_layers = vec![seq0_layer0, seq0_layer1];
    let seq1_layers = vec![seq1_layer0, seq1_layer1];
    let seeds: [&[Qwen3AsrLayerKvCacheState]; 2] = [&seq0_layers, &seq1_layers];

    let prefix_lengths = qwen_batched_seed_written_prefix_lengths(&seeds).expect("prefix lengths");
    assert_eq!(prefix_lengths, vec![2, 1]);
}

#[test]
fn qwen_batched_seed_written_prefix_lengths_rejects_layer_mismatch() {
    let mut seq0_layer0 = Qwen3AsrLayerKvCacheState::new(4, 1, 2);
    seq0_layer0
        .write(0, &[1.0, 2.0], &[10.0, 20.0])
        .expect("seq0 layer0 row0");
    let mut seq0_layer1 = Qwen3AsrLayerKvCacheState::new(4, 1, 2);
    seq0_layer1
        .write(0, &[3.0, 4.0], &[30.0, 40.0])
        .expect("seq0 layer1 row0");
    seq0_layer1
        .write(1, &[5.0, 6.0], &[50.0, 60.0])
        .expect("seq0 layer1 row1");
    let seq0_layers = vec![seq0_layer0, seq0_layer1];
    let seeds: [&[Qwen3AsrLayerKvCacheState]; 1] = [&seq0_layers];

    let error = qwen_batched_seed_written_prefix_lengths(&seeds)
        .expect_err("layer prefix mismatch must fail closed");
    assert!(matches!(
        error,
        GgmlCpuGraphError::UnsupportedInputs {
            reason: "batched resident KV seed layer prefix mismatch"
        }
    ));
}

#[test]
fn segmented_rms_norm_rejects_mismatched_width() {
    let mut values = vec![1.0, 2.0, 3.0];
    let error =
        apply_segmented_rms_norm_with_weight(&mut values, &[1.0, 2.0], 1e-6).expect_err("mismatch");
    assert!(matches!(
        error,
        Qwen3AsrLlmTransformerError::QkNormWidthMismatch { .. }
    ));
}

#[test]
fn dense_projection_weight_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<DenseProjectionWeight>();
    assert_send_sync::<Qwen3AsrLlmLayerAttentionProjection>();
}
