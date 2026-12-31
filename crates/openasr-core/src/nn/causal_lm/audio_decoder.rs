//! Bind shared serial attention to the audio decoder weights and logits head.

use super::{
    LlmSerialPrefill, Qwen3AsrKvCacheCapacity, Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadRuntime,
    Qwen3AsrLlmWholeDecoderGraphExecutor, Qwen3AsrPromptTokenInput, QwenDecoderTailLoadError,
    SerialDecodeOptions, SerialDecodeSession,
};
use crate::api::backend::TranscriptionControl;
use crate::ggml_runtime::GgmlCpuGraphBackend;
use crate::models::mapped_token_embedding::MappedTokenEmbeddingTable;
use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeError;
use thiserror::Error;

/// Only resident graphs can bind quantized projections without changing the
/// host prefill policy. Reject other mixed formats as a unit.
pub(crate) fn cpu_split_weights(resident: bool, tensor_types: impl Iterator<Item = i32>) -> bool {
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};
    let mut has_weight = false;
    for dtype in tensor_types {
        match dtype {
            GGML_TYPE_F16 => has_weight = true,
            GGML_TYPE_Q8_0 if resident => has_weight = true,
            GGML_TYPE_F32 => (),
            _ => return false,
        }
    }
    has_weight
}

/// Only the differences used after graph construction. Retaining the original
/// metadata type also keeps runtime pools and memory quotes family-typed.
pub(crate) trait AudioDecoderMetadata {
    const FAMILY: &'static str;
    const COMPONENT: &'static str;

    fn rope_theta(&self) -> f32;
}

#[derive(Debug, Error)]
pub(crate) enum AudioDecoderError {
    #[error("{0} tensor read failed: {1}")]
    TensorReadFailed(&'static str, String),
    #[error("{0} graph failed: {1}")]
    GraphFailed(&'static str, String),
    #[error("{0} token-embedding gather failed: {1}")]
    TokenEmbeddingFailed(&'static str, String),
    #[error("{0} logits head failed: {1}")]
    LogitsHeadFailed(&'static str, String),
}

pub(crate) struct QwenAudioDecoder<M> {
    whole_decoder: Qwen3AsrLlmWholeDecoderGraphExecutor,
    logits_head: Qwen3AsrLlmLogitsHead,
    logits_runtime: Qwen3AsrLlmLogitsHeadRuntime,
    token_embedding: MappedTokenEmbeddingTable,
    metadata: M,
}

impl<M: AudioDecoderMetadata> QwenAudioDecoder<M> {
    pub(crate) fn map_tail_load_error(error: QwenDecoderTailLoadError) -> AudioDecoderError {
        match error {
            QwenDecoderTailLoadError::TokenEmbedding(error) => {
                AudioDecoderError::TokenEmbeddingFailed(M::COMPONENT, error.to_string())
            }
            other => AudioDecoderError::LogitsHeadFailed(M::COMPONENT, other.to_string()),
        }
    }

    /// Use the same contract for projection, tail and graph. Keep the full
    /// admitted index: the binding can also serve encoder and adapter tensors.
    pub(crate) fn from_contract(
        preflight: &crate::GgufRuntimeSourcePreflight,
        metadata: M,
        contract: &super::QwenDecoderContract,
        rms_norm_epsilon: f32,
        resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput,
    ) -> Result<Self, AudioDecoderError> {
        let backend = resolved_runtime.backend();
        let reader =
            crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight(preflight)
                .map_err(|e| AudioDecoderError::TensorReadFailed(M::COMPONENT, e.to_string()))?;
        let plan = super::QwenWholeDecoderPlan::for_qwen_family(&reader, contract)
            .map_err(|e| AudioDecoderError::TensorReadFailed(M::COMPONENT, e.to_string()))?;
        let super::QwenDecoderTail {
            logits_head,
            token_embedding,
        } = super::load_qwen_decoder_tail_from_contract(
            &reader,
            contract,
            rms_norm_epsilon,
            backend,
        )
        .map_err(Self::map_tail_load_error)?;
        let whole_decoder = super::compile_qwen_whole_decoder_graph_from_prepared_plan(
            super::QwenPreparedDecoderGraphCompileRequest {
                plan: &plan,
                preflight,
                rms_norm_epsilon,
                fused_logits_head: logits_head.fused_top1_spec(),
                token_embedding: token_embedding.device_graph_spec(),
                resolved_runtime,
            },
        )
        .map_err(|e| AudioDecoderError::GraphFailed(M::COMPONENT, e.to_string()))?;
        // Preserve the original single-prompt CPU attention boundary: no
        // intermediate reference rounding until all prompt queries complete.
        Self::from_graph(
            whole_decoder.with_single_prompt_prefill(),
            logits_head,
            token_embedding,
            metadata,
            backend,
        )
    }

    pub(crate) fn from_graph(
        whole_decoder: Qwen3AsrLlmWholeDecoderGraphExecutor,
        logits_head: Qwen3AsrLlmLogitsHead,
        token_embedding: MappedTokenEmbeddingTable,
        metadata: M,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, AudioDecoderError> {
        let logits_runtime = if backend == GgmlCpuGraphBackend::Cpu
            && whole_decoder.supports_graph_reuse()
        {
            logits_head.new_decoder_runtime(backend, whole_decoder.loaded_weights(), true)
        } else {
            logits_head.new_runtime(backend)
        }
        .map_err(|error| AudioDecoderError::LogitsHeadFailed(M::COMPONENT, error.to_string()))?;
        Ok(Self {
            whole_decoder,
            logits_head,
            logits_runtime,
            token_embedding,
            metadata,
        })
    }

    pub(crate) fn serial_session<'a>(
        &'a mut self,
        prompt: Qwen3AsrPromptTokenInput,
        capacity: Qwen3AsrKvCacheCapacity,
        control: &'a TranscriptionControl,
    ) -> Result<SerialDecodeSession<'a>, Seq2SeqGreedyDecodeError> {
        let prefill = if self.whole_decoder.supports_graph_reuse() {
            LlmSerialPrefill::Resident
        } else {
            // Preserve the original single wide prompt compute on fresh lanes.
            LlmSerialPrefill::Whole
        };
        SerialDecodeSession::new(
            &mut self.whole_decoder,
            &self.logits_head,
            &mut self.logits_runtime,
            &self.token_embedding,
            prompt,
            capacity,
            control,
            SerialDecodeOptions {
                rope_theta: self.metadata.rope_theta(),
                prefill,
                allow_top1: true,
                profile: None,
            },
        )
    }

    pub(crate) fn backend_label(&self) -> String {
        self.whole_decoder.backend_label()
    }

    pub(crate) fn graph_lane(&self) -> (GgmlCpuGraphBackend, bool) {
        self.whole_decoder.graph_lane()
    }

    pub(crate) fn uses_native_gqa(&self) -> bool {
        self.whole_decoder.uses_native_gqa()
    }

    pub(crate) fn loaded_weight_binding_identity(
        &self,
    ) -> Option<crate::ggml_runtime::GgmlLoadedWeightBindingIdentity> {
        self.whole_decoder.loaded_weight_binding_identity()
    }

    /// Exact post-build Rust container capacity retained by the resident
    /// decoder actor. Native backend arenas are intentionally excluded: their
    /// graph constructors own admission for the concrete device/lane.
    pub(crate) fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        let label_error = |reason| format!("{} {reason}", M::FAMILY);
        bytes
            .add(
                self.whole_decoder.retained_system_memory_bytes()?,
                "decoder graph handles",
            )
            .map_err(label_error)?;
        bytes
            .add(
                self.logits_head.retained_system_memory_bytes()?,
                "logits head",
            )
            .map_err(label_error)?;
        bytes
            .add(
                self.token_embedding.retained_system_memory_bytes()?,
                "token embedding",
            )
            .map_err(label_error)?;
        Ok(bytes.finish())
    }

    /// Drop per-session CPU scratch before a decoder returns to the actor pool.
    pub(crate) fn release_session_scoped_buffers(&mut self) {
        self.whole_decoder.release_session_scoped_buffers();
    }
}
