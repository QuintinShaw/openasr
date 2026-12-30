//! The Qwen2-parameterized decoder-only LLM stage: loads the LoRA-merged
//! Qwen2-7B-Instruct decoder's projections (`llm.blk.N.*`, has attention
//! bias, no QK-norm -- see `tensor_names`' module doc) through
//! `crate::nn::causal_lm::load_qwen_family_llm_layer_attention_projection_generic` (T3's
//! shared, family-agnostic loader) and drives them through
//! `crate::nn::causal_lm::Qwen3AsrLlmWholeDecoderGraphExecutor` (T3's shared whole-decoder
//! ggml graph executor, also family-agnostic once QK-norm/bias are
//! parameterized) for prefill + single-token decode, seeding/growing the
//! host-side per-layer GQA KV cache (`crate::nn::causal_lm::Qwen3AsrLayerKvCacheState`,
//! dimension-driven, not Qwen2/3-specific) exactly the way
//! `qwen::ggml_executor`'s own prefill/decode loop does.
//!
//! Deliberately does NOT replicate qwen's HIP/discrete-GPU prefill-chunk
//! tuning (`nn::causal_lm`'s `safe_*_prefill_chunk_size_for`): that
//! exists to squeeze ROCm/CUDA prefill latency for a shipped, GPU-tuned
//! family, and FireRedASR2-LLM's stage-4 goal is a correct, single-shot
//! CPU/Metal transcription path (the upstream 40s hard cap keeps prompts
//! short -- well under any chunking threshold), so prefill always runs the
//! plain per-chunk path here.
//!
//! Single-token decode, however, DOES go through
//! `Qwen3AsrLlmWholeDecoderGraphExecutor::run_step_auto`, which transparently
//! reuses the persistent decode graph on the Metal/single-GPU lane: an 8B,
//! 28-layer decoder rebuilding its whole graph every token makes host graph
//! construction (CPU-bound) dominate over Metal compute, starving the GPU
//! (low utilization, one CPU core pegged). That is a generic property of any
//! large LLM-decoder-stage family driving this shared executor, not a
//! qwen-specific GPU tuning knob, so it is on by default here exactly as it
//! is for qwen (see `run_step_auto`'s doc comment for the CPU-vs-GPU
//! eligibility rule).

use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufTensorDataReader, ResolvedFamilyRuntimeInput};
use crate::nn::causal_lm::audio_decoder::{
    AudioDecoderError, AudioDecoderMetadata, QwenAudioDecoder,
};
use crate::nn::causal_lm::{
    QwenDecoderContractGeometry, QwenDecoderTail, QwenPreparedDecoderGraphCompileRequest,
    QwenWholeDecoderPlan, compile_qwen_whole_decoder_graph_from_prepared_plan,
    load_qwen_decoder_tail_from_contract, quoted_qwen_decoder_system_memory_bytes,
};

#[cfg(test)]
use crate::nn::causal_lm::{
    Qwen3AsrLlmLayerAttentionProjection, Qwen3AsrLlmWholeDecoderGraphExecutor,
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_config,
    load_qwen_family_llm_layer_attention_projection_generic, qwen_decoder_graph_config,
};

#[cfg(test)]
use super::runtime_contract::firered_llm_qwen_family_layer_names;
use super::runtime_contract::{
    FIRERED_LLM_RMS_NORM_EPSILON, FIRERED_LLM_ROPE_THETA, FireRedLlmDecoderMetadata,
    firered_llm_qwen_decoder_contract,
};

/// Quotes the host-memory shape retained by one FireRed-LLM decoder actor.
///
/// The actor owns only Rust-side graph handles and the small f32 fallback
/// matrices. GGUF tensor payloads are views into the request's already-open
/// mmap, so their file-backed bytes are deliberately absent from this quote;
/// only the payload metadata vectors/strings are counted. The native ggml
/// arenas and backend allocations are admitted by their graph constructors,
/// not duplicated here.
///
/// `peak_bytes` differs from `retained_bytes` only for a quantized
/// hidden-major token embedding. That compatibility path first materializes a
/// source f32 matrix and then transposes it into the retained token-major
/// matrix, so both matrices are live during construction. All arithmetic is
/// checked because malformed GGUF dimensions must fail closed rather than
/// wrap into an under-quote.
pub(crate) fn quoted_firered_llm_decoder_system_memory_bytes(
    reader: &GgufTensorDataReader,
    metadata: &FireRedLlmDecoderMetadata,
    backend: GgmlCpuGraphBackend,
) -> Result<(u64, u64), String> {
    let contract =
        firered_llm_qwen_decoder_contract(metadata).map_err(|error| error.to_string())?;
    quoted_qwen_decoder_system_memory_bytes(reader, &contract, backend)
}

pub(crate) type FireRedLlmDecoderRuntime = QwenAudioDecoder<FireRedLlmDecoderMetadata>;

impl AudioDecoderMetadata for FireRedLlmDecoderMetadata {
    const FAMILY: &'static str = "firered-llm";
    const COMPONENT: &'static str = "firered-llm decoder";
    const HOST_KV_LABEL: &'static str = "firered-llm.decoder.self-kv.host";

    fn geometry(&self) -> QwenDecoderContractGeometry {
        super::runtime_contract::firered_llm_qwen_decoder_geometry(self)
    }

    fn rope_theta(&self) -> f32 {
        FIRERED_LLM_ROPE_THETA
    }
}

impl FireRedLlmDecoderRuntime {
    #[cfg(test)]
    pub(crate) fn new_from_preflight(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        metadata: FireRedLlmDecoderMetadata,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
    ) -> Result<Self, AudioDecoderError> {
        Self::new_from_preflight_impl(
            preflight,
            metadata,
            backend,
            ResolvedFamilyRuntimeInput::resolve(
                Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            ),
        )
    }

    pub(crate) fn new_from_preflight_with_native_gqa(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        metadata: FireRedLlmDecoderMetadata,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, AudioDecoderError> {
        let backend = resolved_runtime.backend();
        Self::new_from_preflight_impl(preflight, metadata, backend, resolved_runtime)
    }

    fn new_from_preflight_impl(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        metadata: FireRedLlmDecoderMetadata,
        backend: crate::ggml_runtime::GgmlCpuGraphBackend,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, AudioDecoderError> {
        let reader =
            crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(preflight)
                .map_err(|error| {
                    AudioDecoderError::TensorReadFailed(
                        FireRedLlmDecoderMetadata::COMPONENT,
                        error.to_string(),
                    )
                })?;
        // Bind the Qwen decoder contract exactly once for plan + tail + compile.
        let contract = firered_llm_qwen_decoder_contract(&metadata).map_err(|error| {
            AudioDecoderError::TensorReadFailed(
                FireRedLlmDecoderMetadata::COMPONENT,
                error.to_string(),
            )
        })?;
        let decoder_plan =
            QwenWholeDecoderPlan::for_qwen_family(&reader, &contract).map_err(|error| {
                AudioDecoderError::TensorReadFailed(
                    FireRedLlmDecoderMetadata::COMPONENT,
                    error.to_string(),
                )
            })?;
        let QwenDecoderTail {
            logits_head,
            token_embedding,
        } = load_qwen_decoder_tail_from_contract(
            &reader,
            &contract,
            FIRERED_LLM_RMS_NORM_EPSILON,
            backend,
        )
        .map_err(Self::map_tail_load_error)?;
        let compile_request = QwenPreparedDecoderGraphCompileRequest {
            plan: &decoder_plan,
            preflight,
            rms_norm_epsilon: FIRERED_LLM_RMS_NORM_EPSILON,
            fused_logits_head: logits_head.fused_top1_spec(),
            token_embedding: token_embedding.device_graph_spec(),
            resolved_runtime,
        };
        let whole_decoder = compile_qwen_whole_decoder_graph_from_prepared_plan(compile_request)
            .map_err(|error| {
                AudioDecoderError::GraphFailed(
                    FireRedLlmDecoderMetadata::COMPONENT,
                    error.to_string(),
                )
            })?;
        Self::from_graph(
            whole_decoder,
            logits_head,
            token_embedding,
            metadata,
            backend,
        )
    }
}

/// T5 (per-segment numeric parity against an independent PyTorch reference):
/// dumps embedding / single-decoder-block / final_norm+lm_head outputs on
/// fixed synthetic inputs to flat files that
/// `scratchpad/fr2-t5-parity/compare_parity.py` reads and diffs against a
/// from-scratch `transformers.Qwen2DecoderLayer` / manual embedding-gather /
/// RMSNorm+matmul reference built from the same merged safetensors the `.oasr`
/// pack was converted from. Deliberately tests the REAL production load path
/// (`Qwen3AsrLlmWholeDecoderGraphExecutor`, `Qwen3AsrLlmLogitsHead`,
/// `MappedTokenEmbeddingTable`) against the real q8_0 dev pack, not a
/// hand-rolled parallel implementation -- this is what caught the
/// zero-copy-bind tensor-naming bug this module's history fixed (see
/// `new_with_adapter`'s doc comment on `inner.attn_output_name`/`ffn_*_name`).
#[cfg(test)]
mod parity_tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::models::runtime_contract::ScalarMetadataView;

    fn dev_pack_path() -> Option<PathBuf> {
        crate::testing::external_test_fixture_path(
            "OPENASR_FIRERED_LLM_PACK",
            "FireRed2 LLM .oasr pack",
        )
        .inspect_err(|skip| eprintln!("skipping: {skip}"))
        .ok()
    }

    fn dump_dir() -> Option<PathBuf> {
        crate::testing::external_test_fixture_path(
            "OPENASR_FIRERED_LLM_PARITY_DUMP_DIR",
            "FireRed2 LLM parity output directory",
        )
        .inspect_err(|skip| eprintln!("skipping: {skip}"))
        .ok()
    }

    /// Deterministic pseudo-random f32 generator (xorshift64*, no external
    /// `rand` dependency needed for a test-only fixture) -- values scaled to a
    /// modest range so summed multi-layer activations stay well clear of f16/
    /// q8_0 dynamic-range edge cases that would make the parity check about
    /// quantization noise rather than wiring correctness.
    fn deterministic_f32_vec(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed ^ 0x9E3779B97F4A7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // top 24 bits -> uniform in [-1, 1)
            let unit = ((state >> 40) as u32 & 0x00FF_FFFF) as f32 / 16_777_216.0;
            out.push(unit * 2.0 - 1.0);
        }
        out
    }

    fn write_f32_dump(dir: &Path, name: &str, values: &[f32]) {
        fs::create_dir_all(dir).expect("create dump dir");
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fs::write(dir.join(format!("{name}.f32le")), bytes)
            .unwrap_or_else(|error| panic!("write dump {name}: {error}"));
    }

    fn write_json_dump(dir: &Path, name: &str, json: &serde_json::Value) {
        fs::create_dir_all(dir).expect("create dump dir");
        fs::write(
            dir.join(format!("{name}.json")),
            serde_json::to_vec_pretty(json).expect("serialize json dump"),
        )
        .unwrap_or_else(|error| panic!("write json dump {name}: {error}"));
    }

    /// Load ONE decoder layer's projections directly by real layer index (not
    /// via `FireRedLlmDecoderRuntime::new`'s all-28-layers loop), so a
    /// single-layer `Qwen3AsrLlmWholeDecoderGraphExecutor` can be built and
    /// run in isolation -- this is what makes block-1 / block-14 / block-28
    /// (real indices 0/13/27) independently testable segments rather than
    /// only observable as one opaque 28-layer stack output.
    fn load_one_layer_projection(
        reader: &crate::ggml_runtime::GgufTensorDataReader,
        metadata: &FireRedLlmDecoderMetadata,
        layer_index: usize,
    ) -> Qwen3AsrLlmLayerAttentionProjection {
        let generic = load_qwen_family_llm_layer_attention_projection_generic(
            reader,
            firered_llm_qwen_family_layer_names(layer_index),
            metadata.d_model,
            metadata.n_heads,
            metadata.n_kv_heads,
            metadata.head_dim,
            false,
        )
        .unwrap_or_else(|error| panic!("load layer {layer_index} projection: {error}"));
        Qwen3AsrLlmLayerAttentionProjection::Generic(generic)
    }

    /// Dump one decoder block's isolated 3-position causal-prefill forward
    /// (real positions 0/1/2, real RoPE theta, real GQA/bias wiring) on a
    /// fixed synthetic hidden-state input -- independent of every other layer
    /// and of the token embedding table, so a mismatch localizes to this one
    /// block.
    fn dump_one_block_segment(
        reader: &crate::ggml_runtime::GgufTensorDataReader,
        runtime_source: &crate::GgmlRuntimeSource,
        metadata: &FireRedLlmDecoderMetadata,
        layer_index: usize,
        segment_name: &str,
        dir: &Path,
    ) {
        let token_count = 3usize;
        let input = deterministic_f32_vec(
            0xB10C_0000 + layer_index as u64,
            token_count * metadata.d_model,
        );
        let projection = load_one_layer_projection(reader, metadata, layer_index);
        let mut executor = Qwen3AsrLlmWholeDecoderGraphExecutor::new(
            &[projection],
            Some(runtime_source),
            crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        )
        .unwrap_or_else(|error| panic!("{segment_name} single-layer executor: {error}"));
        let step = executor
            .run_prefill(&input, token_count, FIRERED_LLM_ROPE_THETA)
            .unwrap_or_else(|error| panic!("{segment_name} prefill: {error}"));

        write_f32_dump(dir, &format!("{segment_name}_input"), &input);
        write_f32_dump(dir, &format!("{segment_name}_output"), &step.hidden);
        write_json_dump(
            dir,
            &format!("{segment_name}_meta"),
            &serde_json::json!({
                "real_layer_index": layer_index,
                "token_count": token_count,
                "d_model": metadata.d_model,
                "n_heads": metadata.n_heads,
                "n_kv_heads": metadata.n_kv_heads,
                "head_dim": metadata.head_dim,
                "rope_theta": FIRERED_LLM_ROPE_THETA,
                "rms_norm_epsilon": FIRERED_LLM_RMS_NORM_EPSILON,
            }),
        );
    }

    #[test]
    #[ignore = "requires the private ~8.9GB dev-only firered2-llm-q8_0.oasr pack; dumps fixed-input \
                per-segment outputs to scratchpad/fr2-t5-parity for compare_parity.py to diff \
                against an independent PyTorch reference -- see this module's parity_tests doc"]
    fn dump_parity_segments_for_python_reference_comparison() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        if !pack_path.exists() {
            eprintln!("skipping: {} not present", pack_path.display());
            return;
        }
        let Some(dir) = dump_dir() else {
            return;
        };

        let gguf_metadata =
            crate::ggml_runtime::read_gguf_metadata(&pack_path).expect("read gguf metadata");
        let decoder_metadata =
            super::super::runtime_contract::parse_firered_llm_decoder_metadata(&gguf_metadata)
                .expect("parse decoder metadata");
        eprintln!("decoder_metadata = {decoder_metadata:?}");
        write_json_dump(
            &dir,
            "manifest",
            &serde_json::json!({
                "n_layers": decoder_metadata.n_layers,
                "d_model": decoder_metadata.d_model,
                "n_heads": decoder_metadata.n_heads,
                "n_kv_heads": decoder_metadata.n_kv_heads,
                "head_dim": decoder_metadata.head_dim,
                "vocab_size": decoder_metadata.vocab_size,
                "block_segments": ["block0", "block13", "block27"],
                "block_real_layer_indices": [0, 13, decoder_metadata.n_layers - 1],
            }),
        );

        let runtime_source =
            crate::validate_ggml_runtime_source_path(&pack_path).expect("runtime source");
        let reader =
            crate::ggml_runtime::GgufTensorDataReader::from_runtime_source(&runtime_source)
                .expect("open gguf tensor reader");

        // --- Segment: embedding gather ---
        let contract =
            firered_llm_qwen_decoder_contract(&decoder_metadata).expect("bind decoder contract");
        let QwenDecoderTail {
            logits_head,
            token_embedding,
        } = load_qwen_decoder_tail_from_contract(
            &reader,
            &contract,
            FIRERED_LLM_RMS_NORM_EPSILON,
            crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
        )
        .expect("load decoder tail");
        let embedding_token_ids: Vec<u32> = vec![0, 1000, 50_000, 100_000, 151_643, 151_646];
        let embedding_rows = token_embedding
            .gather_rows(&embedding_token_ids)
            .expect("gather embedding rows");
        write_json_dump(
            &dir,
            "embedding_token_ids",
            &serde_json::json!({ "token_ids": embedding_token_ids }),
        );
        write_f32_dump(&dir, "embedding_output", &embedding_rows);

        // --- Segments: block 0 (first), block 13 (14th), block 27 (last) ---
        dump_one_block_segment(
            &reader,
            &runtime_source,
            &decoder_metadata,
            0,
            "block0",
            &dir,
        );
        dump_one_block_segment(
            &reader,
            &runtime_source,
            &decoder_metadata,
            13,
            "block13",
            &dir,
        );
        dump_one_block_segment(
            &reader,
            &runtime_source,
            &decoder_metadata,
            decoder_metadata.n_layers - 1,
            "block27",
            &dir,
        );

        // --- Segment: final_norm -> lm_head (fused; the only exposed API) ---
        let mut logits_runtime = logits_head
            .new_runtime(crate::ggml_runtime::GgmlCpuGraphBackend::Cpu)
            .expect("build logits runtime");
        let final_hidden = deterministic_f32_vec(0xF14A_1000, decoder_metadata.d_model);
        let logits = logits_runtime
            .compute_logits_for_last_hidden(&logits_head, &final_hidden)
            .expect("compute final logits");
        write_f32_dump(&dir, "final_norm_lm_head_input", &final_hidden);
        write_f32_dump(&dir, "final_norm_lm_head_output", &logits);

        eprintln!("dumped parity segments to {}", dir.display());
    }

    #[test]
    #[ignore = "requires the private ~8.9GB dev-only firered2-llm-q8_0.oasr pack; construction-only \
                smoke check for the zero-copy tensor-name wiring this module's history fixed"]
    fn probe_decoder_runtime_construction_against_real_pack() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        if !pack_path.exists() {
            eprintln!("skipping: {} not present", pack_path.display());
            return;
        }
        let metadata = crate::ggml_runtime::read_gguf_metadata(&pack_path).expect("read metadata");
        let _ = metadata.get_string_scalar("firered_llm.llm.n_layers");
        let decoder_metadata =
            super::super::runtime_contract::parse_firered_llm_decoder_metadata(&metadata)
                .expect("parse decoder metadata");
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&pack_path).expect("runtime source");
        let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(
            &runtime_source,
        )
        .expect("runtime preflight");
        FireRedLlmDecoderRuntime::new_from_preflight(
            &preflight,
            decoder_metadata,
            crate::ggml_runtime::GgmlCpuGraphConfig::runtime_default().backend,
        )
        .expect("decoder runtime constructs against the real pack");
    }

    #[test]
    #[ignore = "manual direct-GPU numeric regression: set OPENASR_FIRERED_LLM_PACK and \
                OPENASR_GGML_BACKEND=metal|cuda|hip|vulkan"]
    fn direct_gpu_resident_prefill_128_tokens_remains_finite() {
        let pack_path = dev_pack_path().expect("set OPENASR_FIRERED_LLM_PACK to a real pack");
        let runtime_source =
            crate::validate_ggml_runtime_source_path(&pack_path).expect("runtime source");
        let preflight = crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index_from_source(
            &runtime_source,
        )
        .expect("runtime preflight");
        let decoder_metadata =
            super::super::runtime_contract::parse_firered_llm_decoder_metadata(&preflight.metadata)
                .expect("parse decoder metadata");
        let reader = crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(
            &preflight,
        )
        .expect("runtime tensor reader");
        let contract =
            firered_llm_qwen_decoder_contract(&decoder_metadata).expect("decoder contract");
        let plan = QwenWholeDecoderPlan::for_qwen_family(&reader, &contract)
            .expect("decoder materialization plan");
        let resolved_runtime = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::Accelerated),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        let backend = resolved_runtime.backend();
        assert_ne!(backend, crate::ggml_runtime::GgmlCpuGraphBackend::Cpu);
        let mut graph_config = qwen_decoder_graph_config(backend);
        graph_config.backend = backend;
        graph_config.use_scheduler = false;
        let mut decoder = compile_qwen_whole_decoder_graph_from_prepared_plan_with_config(
            QwenPreparedDecoderGraphCompileRequest {
                plan: &plan,
                preflight: &preflight,
                rms_norm_epsilon: FIRERED_LLM_RMS_NORM_EPSILON,
                fused_logits_head: None,
                token_embedding: None,
                resolved_runtime,
            },
            graph_config,
        )
        .expect("direct GPU decoder");
        assert_eq!(decoder.graph_lane(), (backend, false));
        let token_count = 128_usize;
        let hidden = deterministic_f32_vec(
            0xD1A6_0000,
            token_count
                .checked_mul(decoder_metadata.d_model)
                .expect("diagnostic hidden size"),
        );
        let control = std::sync::Arc::new(crate::api::backend::TranscriptionControl::new());
        let output = decoder
            .run_prefill_into_reused_batched(
                &hidden,
                token_count,
                1,
                token_count,
                FIRERED_LLM_ROPE_THETA,
                &control,
            )
            .expect("direct GPU resident prefill");
        assert!(output.hidden.iter().all(|value| value.is_finite()));
    }
}
