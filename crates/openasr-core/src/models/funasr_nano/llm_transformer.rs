//! Bind FunASR's Qwen3 decoder metadata to the shared audio decoder.

use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufTensorDataReader, ResolvedFamilyRuntimeInput};
use crate::nn::causal_lm::audio_decoder::{
    AudioDecoderError, AudioDecoderMetadata, QwenAudioDecoder,
};
use crate::nn::causal_lm::quoted_qwen_decoder_system_memory_bytes;
#[cfg(test)]
use crate::nn::causal_lm::{QwenWholeDecoderPlan, load_qwen_decoder_tail_from_contract};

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

    fn rope_theta(&self) -> f32 {
        FUNASR_NANO_ROPE_THETA
    }
}

impl FunasrNanoDecoderRuntime {
    pub(crate) fn new_from_preflight(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        metadata: FunasrNanoDecoderMetadata,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, AudioDecoderError> {
        let contract = funasr_nano_qwen_decoder_contract(&metadata).map_err(|error| {
            AudioDecoderError::TensorRead(FunasrNanoDecoderMetadata::COMPONENT, error.to_string())
        })?;
        Self::from_contract(
            preflight,
            metadata,
            &contract,
            FUNASR_NANO_RMS_NORM_EPSILON,
            resolved_runtime,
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
    fn combo_pack_decoder_preserves_budget_and_cancellation() {
        use crate::api::backend::{TranscriptionControl, WorkProgressObserver};
        use crate::models::decode_policy_component_registry::{
            BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
        };
        use crate::models::seq2seq_greedy_decode::{
            Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeStepExecutor,
            Seq2SeqGreedyDecodeStepInput, Seq2SeqGreedyDecodeStopReason,
        };
        use crate::nn::causal_lm::{Qwen3AsrKvCacheCapacity, Qwen3AsrPromptTokenInput};
        use std::sync::Arc;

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
        let vocab_size = decoder.vocab_size;
        let mut decoder =
            FunasrNanoDecoderRuntime::new_from_preflight(&preflight, decoder, resolved_runtime)
                .expect("combo pack must load through whole-decoder weight context");
        let prompt = Qwen3AsrPromptTokenInput {
            token_ids: vec![3, 4],
            audio_rows: Vec::new(),
            audio_positions: Vec::new(),
        };
        let capacity = Qwen3AsrKvCacheCapacity::new(4, 4).unwrap();
        let ready = Arc::new(TranscriptionControl::new());
        let mut steps = decoder
            .serial_session(prompt.clone(), capacity, &ready)
            .unwrap();
        let first = steps
            .decode_step_logits(Seq2SeqGreedyDecodeStepInput {
                initial_prompt_tokens: &prompt.token_ids,
                generated_tokens: &[],
                step_index: 0,
            })
            .unwrap();
        // Keep EOT outside the maximum plateau so one token necessarily
        // exhausts the budget, irrespective of the tiny pack's token choice.
        let eot_token_id = first
            .logits
            .iter()
            .position(|score| first.logits.iter().any(|other| other > score))
            .unwrap_or(vocab_size - 1) as u32;
        let mut run = |limit, control: &Arc<TranscriptionControl>, observer| {
            let mut steps = decoder
                .serial_session(prompt.clone(), capacity, control)
                .unwrap();
            run_builtin_seq2seq_decode_policy(
                crate::arch::FUNASR_NANO_DECODE_POLICY_ID,
                &BuiltinSeq2SeqDecodePolicyConfigInput {
                    initial_prompt_tokens: prompt.token_ids.clone(),
                    eot_token_id,
                    vocab_size,
                    max_generated_tokens: limit,
                },
                &(),
                None,
                &mut steps,
                &|_| Ok(String::new()),
                control,
                observer,
                None,
            )
        };
        let cap_prefix = |result: Result<Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeError>| {
            let result = result.expect("the cap preserves a valid prefix");
            assert_eq!(
                result.stop_reason,
                Seq2SeqGreedyDecodeStopReason::BudgetExhausted
            );
            assert_eq!(result.generated_tokens.len(), 1);
            result.generated_tokens[0]
        };
        let expected = cap_prefix(run(1, &ready, None));
        let canceled = Arc::new(TranscriptionControl::new());
        let cancel = Arc::clone(&canceled);
        let observer = WorkProgressObserver::new(move |_, _| cancel.request_cancel());
        assert!(matches!(
            run(2, &canceled, Some(&observer)),
            Err(Seq2SeqGreedyDecodeError::Canceled)
        ));
        assert_eq!(cap_prefix(run(1, &ready, None)), expected);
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
