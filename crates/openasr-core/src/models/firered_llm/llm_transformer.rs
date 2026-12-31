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
    AudioDecoderError, AudioDecoderMetadata, LegacyAudioDecoderMetadata, QwenAudioDecoder,
};
use crate::nn::causal_lm::{
    QwenDecoderContractGeometry, QwenDecoderTail, QwenPreparedDecoderGraphCompileRequest,
    QwenWholeDecoderPlan, compile_qwen_whole_decoder_graph_from_prepared_plan,
    load_qwen_decoder_tail_from_contract, quoted_qwen_decoder_system_memory_bytes,
};

#[cfg(test)]
use crate::nn::causal_lm::{
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_config, qwen_decoder_graph_config,
};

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

    fn rope_theta(&self) -> f32 {
        FIRERED_LLM_ROPE_THETA
    }
}

impl LegacyAudioDecoderMetadata for FireRedLlmDecoderMetadata {
    const HOST_KV_LABEL: &'static str = "firered-llm.decoder.self-kv.host";

    fn geometry(&self) -> QwenDecoderContractGeometry {
        super::runtime_contract::firered_llm_qwen_decoder_geometry(self)
    }
}

impl FireRedLlmDecoderRuntime {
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

#[cfg(test)]
mod parity_tests {
    use std::path::PathBuf;

    use super::*;

    fn dev_pack_path() -> Option<PathBuf> {
        crate::testing::external_test_fixture_path(
            "OPENASR_FIRERED_LLM_PACK",
            "FireRed2 LLM .oasr pack",
        )
        .inspect_err(|skip| eprintln!("skipping: {skip}"))
        .ok()
    }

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
