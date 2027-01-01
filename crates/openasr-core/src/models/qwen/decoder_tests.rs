use super::decoder_test_support::load_qwen3_llm_attention_projections_from_reader;
use super::runtime_contract::Qwen3AsrExecutionMetadata;
use super::tensor_names::llm_layer_tensor_names;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgufTensorDataReader, ResolvedFamilyRuntimeInput,
};
use crate::nn::causal_lm::test_support;
use crate::nn::causal_lm::{
    LlmLayerAttentionProjection, LlmWholeDecoderGraphExecutor, LlmWholeStepOutput,
    QwenWholeDecoderPlan, qwen_llm_uses_resident_kv_graph,
    test_support::deterministic_prefill_hidden,
};
use crate::nn::decoder::LlmKvCachePolicy;
use std::{collections::BTreeMap, path::PathBuf};

use crate::models::qwen::runtime_contract::parse_qwen3_execution_metadata;

use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

use crate::{read_gguf_metadata_from_runtime_source, validate_ggml_runtime_source_path};

const QWEN_PREFILL_REAL_PACK_ENV: &str = "OPENASR_QWEN_PREFILL_REAL_PACK";

const QWEN_PREFILL_TOKENS_ENV: &str = "OPENASR_QWEN_PREFILL_TOKENS";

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
            if prefill == LlmSerialPrefill::Whole {
                let skipped_row = session.decode_step_logits(Seq2SeqGreedyDecodeStepInput {
                    initial_prompt_tokens: &prompt,
                    generated_tokens: &[1, 1],
                    step_index: 2,
                });
                assert!(matches!(
                    skipped_row,
                    Err(Seq2SeqGreedyDecodeError::DecoderStepFailed { .. })
                ));
            }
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
        .run_stateless_prefill(hidden, token_count, 1_000_000.0)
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
