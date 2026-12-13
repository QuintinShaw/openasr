//! The Qwen3-0.6B decoder-only LLM stage, reusing `qwen`'s family-agnostic
//! decoder machinery byte-for-byte: `qwen::load_qwen_family_llm_layer_attention_projection_generic`
//! for layer projections (QK-norm present, no attention bias -- the Qwen3
//! parameterization, same `Option` flips `moss_transcribe_diarize::llm_decoder`
//! uses), `qwen::Qwen3AsrLlmWholeDecoderGraphExecutor` for the whole-decoder
//! ggml graph, `qwen::Qwen3AsrLayerKvCacheState` for the host-side per-layer
//! GQA KV cache, and `qwen::Qwen3AsrLlmLogitsHead` /
//! `qwen::MappedTokenEmbeddingTable` for the output/embedding stage. Mirrors
//! `moss_transcribe_diarize::llm_decoder`'s exact shape (both drive the same
//! shared executor with a stock Qwen3-0.6B decoder).

use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufTensorDataReader, ResolvedFamilyRuntimeInput};
use crate::models::qwen::audio_decoder::{
    AudioDecoderError, AudioDecoderMetadata, QwenAudioDecoder,
};
use crate::models::qwen::{
    QwenDecoderContractGeometry, QwenDecoderTail, QwenPreparedDecoderGraphCompileRequest,
    QwenWholeDecoderPlan, compile_qwen_whole_decoder_graph_from_prepared_plan,
    load_qwen_decoder_tail_from_contract, quoted_qwen_decoder_system_memory_bytes,
};

use super::runtime_contract::{
    FUNASR_NANO_RMS_NORM_EPSILON, FUNASR_NANO_ROPE_THETA, FunasrNanoDecoderMetadata,
    funasr_nano_qwen_decoder_contract,
};
#[cfg(test)]
use super::tensor_names::LLM_TOKEN_EMBD_WEIGHT;

/// Exact Rust/system-memory quote for one resident FunASR-Nano decoder actor.
/// Native ggml arenas account their own backend-domain allocations; this quote
/// covers only graph-handle containers and any materialized host logits or
/// token-embedding matrices. Construction-phase liveness follows `new`: the
/// temporary decoder plan survives until the whole-decoder graph is built.
pub(crate) fn quoted_funasr_nano_decoder_system_memory_bytes(
    reader: &GgufTensorDataReader,
    metadata: &FunasrNanoDecoderMetadata,
    backend: GgmlCpuGraphBackend,
) -> Result<(u64, u64), String> {
    let contract =
        funasr_nano_qwen_decoder_contract(metadata).map_err(|error| error.to_string())?;
    quoted_qwen_decoder_system_memory_bytes(reader, &contract, backend)
}

pub(crate) type FunasrNanoDecoderRuntime = QwenAudioDecoder<FunasrNanoDecoderMetadata>;

impl AudioDecoderMetadata for FunasrNanoDecoderMetadata {
    const FAMILY: &'static str = "funasr-nano";
    const COMPONENT: &'static str = "funasr-nano decoder";
    const HOST_KV_LABEL: &'static str = "funasr-nano.decoder.self-kv.host";

    fn geometry(&self) -> QwenDecoderContractGeometry {
        super::runtime_contract::funasr_nano_qwen_decoder_geometry(self)
    }

    fn rope_theta(&self) -> f32 {
        FUNASR_NANO_ROPE_THETA
    }

    fn kv_write_error(layer: usize, position: usize, reason: String) -> String {
        format!("layer {layer} token {position} write failed: {reason}")
    }
}

impl FunasrNanoDecoderRuntime {
    pub(crate) fn new_from_preflight(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        metadata: FunasrNanoDecoderMetadata,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, AudioDecoderError> {
        let backend = resolved_runtime.backend();
        let reader =
            crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(preflight)
                .map_err(|error| {
                    AudioDecoderError::TensorReadFailed(
                        FunasrNanoDecoderMetadata::COMPONENT,
                        error.to_string(),
                    )
                })?;
        // Decoder fail-closed is admission-time
        // (`validate_funasr_nano_runtime_tensors_with_index`) plus known-name
        // shape checks inside the shared Qwen planner / contract-projected tail
        // loader. Do NOT install a shared-index allowlist here: the whole-
        // decoder graph materializer enumerates every pack tensor through
        // `load_gguf_weight_context_from_preflight`, and FunASR ships a
        // combined encoder+adapter+decoder pack -- a decoder-only allowlist
        // would hide the non-decoder weights and break production load.
        //
        // Bind the Qwen decoder contract exactly once: planner + tail + compile
        // all consume this value (no second geometry/options/names assembly).
        let contract = super::runtime_contract::funasr_nano_qwen_decoder_contract(&metadata)
            .map_err(|error| {
                AudioDecoderError::TensorReadFailed(
                    FunasrNanoDecoderMetadata::COMPONENT,
                    error.to_string(),
                )
            })?;
        let decoder_plan =
            QwenWholeDecoderPlan::for_qwen_family(&reader, &contract).map_err(|error| {
                AudioDecoderError::TensorReadFailed(
                    FunasrNanoDecoderMetadata::COMPONENT,
                    error.to_string(),
                )
            })?;
        let QwenDecoderTail {
            logits_head,
            token_embedding,
        } = load_qwen_decoder_tail_from_contract(
            &reader,
            &contract,
            FUNASR_NANO_RMS_NORM_EPSILON,
            backend,
        )
        .map_err(Self::map_tail_load_error)?;
        // Structural Prepared Graph Plan adoption: plan is host-owned metadata
        // built at prepare; the shared compile seam is the only backend
        // materialize path (same entry MOSS-TD uses). No performance claim is
        // implied, and no family-local graph assembly remains here.
        let whole_decoder = compile_qwen_whole_decoder_graph_from_prepared_plan(
            QwenPreparedDecoderGraphCompileRequest {
                plan: &decoder_plan,
                preflight,
                rms_norm_epsilon: FUNASR_NANO_RMS_NORM_EPSILON,
                fused_logits_head: logits_head.fused_top1_spec(),
                token_embedding: token_embedding.device_graph_spec(),
                resolved_runtime,
            },
        )
        .map_err(|error| {
            AudioDecoderError::GraphFailed(FunasrNanoDecoderMetadata::COMPONENT, error.to_string())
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
mod trace_tests {
    use super::*;
    use crate::ggml_runtime::GgmlCpuGraphBackend;
    use crate::models::funasr_nano::runtime_contract::{
        FunasrNanoDecoderMetadata, funasr_nano_decoder_read_guard,
        funasr_nano_decoder_tensor_descriptors, funasr_nano_qwen_decoder_contract,
        parse_funasr_nano_decoder_metadata,
    };
    use crate::models::tensor_binding::{
        assert_trace_matches_descriptor_set, project_fixture_tensors,
    };
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};

    fn tiny_decoder_metadata() -> FunasrNanoDecoderMetadata {
        FunasrNanoDecoderMetadata {
            n_layers: 1,
            d_model: 16,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            ffn_dim: 32,
            vocab_size: 64,
            max_positions: 128,
            chatml_im_start_token_id: 1,
            chatml_im_end_token_id: 2,
            endoftext_token_id: 0,
        }
    }

    /// Logical-binding read-set evidence for the decoder half: run the real
    /// plan, logits, and embedding loaders over a synthetic pack projected
    /// from the decoder contract itself, with the index access trace enabled,
    /// and assert the traced read set equals the decoder descriptor set name
    /// for name and shape for shape.
    ///
    /// This covers the logical loaders only. It does NOT exercise the physical
    /// whole-decoder weight-context enumeration
    /// (`load_gguf_weight_context_from_preflight`), which walks every pack
    /// tensor -- that path is covered by
    /// `combo_pack_decoder_new_from_preflight_succeeds`. Encoder and adaptor
    /// halves have their own trace certificates
    /// (`encoder_graph::trace_tests`, `adapter_graph::trace_tests`); this is
    /// not a whole-family access-trace claim.
    #[test]
    fn decoder_logical_loader_read_trace_equals_the_contract_descriptors() {
        let metadata = tiny_decoder_metadata();
        let descriptors = funasr_nano_decoder_tensor_descriptors(&metadata)
            .expect("tiny decoder geometry must expand");
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("funasr-nano-decoder-trace.oasr");
        let mut spec = TinyGgufFixtureSpec::new(std::collections::BTreeMap::new());
        for (name, dims) in project_fixture_tensors(&descriptors) {
            spec = spec.with_tensor_shape(name, dims);
        }
        write_tiny_gguf_runtime_source(&path, &spec).expect("write trace pack");

        let reader = crate::ggml_runtime::GgufTensorDataReader::from_path(&path).expect("reader");
        reader.tensor_index().enable_access_trace();

        // Same single-bind production shape: one contract value drives plan + tail.
        let contract = funasr_nano_qwen_decoder_contract(&metadata).expect("bind decoder contract");
        QwenWholeDecoderPlan::for_qwen_family(&reader, &contract).expect("plan decoder");
        load_qwen_decoder_tail_from_contract(
            &reader,
            &contract,
            FUNASR_NANO_RMS_NORM_EPSILON,
            GgmlCpuGraphBackend::Cpu,
        )
        .expect("load decoder tail");

        assert_trace_matches_descriptor_set(&reader.tensor_index().access_trace(), &descriptors);
    }

    /// Local contract-name guard: the decoder descriptor set is the
    /// authoritative logical read list. Shared Qwen loaders do not take a
    /// guard parameter, so this stays a local `contains` check rather than a
    /// shared-index policy.
    #[test]
    fn decoder_read_guard_lists_only_contract_names() {
        let metadata = tiny_decoder_metadata();
        let guard = funasr_nano_decoder_read_guard(&metadata).expect("decoder guard");
        assert!(
            !guard.contains("off.contract.weight"),
            "off-contract names must not be in the decoder read set"
        );
        assert!(
            guard.contains(LLM_TOKEN_EMBD_WEIGHT),
            "required contract tensors must remain listed"
        );
        for descriptor in funasr_nano_decoder_tensor_descriptors(&metadata)
            .expect("tiny decoder geometry must expand")
        {
            assert!(
                guard.contains(&descriptor.tensor_name),
                "descriptor {} must be listed",
                descriptor.tensor_name
            );
        }
    }

    /// Production regression gate: FunASR ships a combined
    /// encoder+adapter+decoder pack. `new_from_preflight` must succeed on that
    /// combo pack because the whole-decoder graph materializer enumerates every
    /// pack tensor (not only decoder contract names).
    #[test]
    fn combo_pack_decoder_new_from_preflight_succeeds() {
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("funasr-nano-combo-decoder.oasr");
        let spec = TinyGgufFixtureSpec::funasr_nano_oasr_v1_runtime_ready("funasr-nano-combo");
        write_tiny_gguf_runtime_source(&path, &spec).expect("write combo pack");
        let preflight = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path)
            .expect("combo pack preflight");
        let decoder = parse_funasr_nano_decoder_metadata(preflight.metadata())
            .expect("parse decoder metadata from combo pack");
        let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        FunasrNanoDecoderRuntime::new_from_preflight(&preflight, decoder, resolved_runtime)
            .expect("combo pack must load through whole-decoder weight context");
    }

    /// Missing a decoder-contract tensor still fails closed through the real
    /// production constructor (planner / logits / embedding known-name checks).
    #[test]
    fn decoder_new_from_preflight_fails_closed_when_a_contract_tensor_is_absent() {
        let metadata = tiny_decoder_metadata();
        let mut descriptors = funasr_nano_decoder_tensor_descriptors(&metadata)
            .expect("tiny decoder geometry must expand");
        // Drop one required layer weight.
        descriptors.retain(|d| d.tensor_name != "blk.0.attn_q.weight");
        let temp = tempfile::tempdir().expect("temp dir");
        let path = temp.path().join("funasr-nano-decoder-missing.oasr");
        let mut spec = TinyGgufFixtureSpec::new(std::collections::BTreeMap::new());
        for (name, dims) in project_fixture_tensors(&descriptors) {
            // Also stamp a few off-contract names so the pack is non-empty beyond
            // the decoder half -- the fail path must still be the missing contract
            // tensor, not an empty-pack edge case.
            spec = spec.with_tensor_shape(name, dims);
        }
        spec = spec.with_tensor_shape("enc.blk.0.attn_norm.weight".to_string(), vec![16]);
        write_tiny_gguf_runtime_source(&path, &spec).expect("write pack");

        let preflight = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path)
            .expect("preflight");
        let resolved_runtime = ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::AllBackends,
        );
        let result =
            FunasrNanoDecoderRuntime::new_from_preflight(&preflight, metadata, resolved_runtime);
        let error = match result {
            Ok(_) => panic!("missing attn_q must fail closed"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(
            message.contains("attn_q") || message.contains("missing"),
            "unexpected error: {message}"
        );
    }
}
