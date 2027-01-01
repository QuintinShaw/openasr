//! MOSS decoder weights, stage placement and the shared serial session.

use std::sync::Arc;

use thiserror::Error;

use crate::ggml_runtime::ResolvedFamilyRuntimeInput;
use crate::models::mapped_token_embedding::MappedTokenEmbeddingTable;
use crate::nn::causal_lm::{
    LlmKvCacheCapacity, LlmLogitsHead, LlmLogitsHeadRuntime, LlmPromptTokenInput, LlmSerialPrefill,
    LlmWholeDecoderGraphExecutor, QwenPreparedDecoderGraphCompileRequest, QwenWholeDecoderPlan,
    SerialDecodeOptions, SerialDecodeSession,
    compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa,
};

use super::runtime_contract::{MOSS_TD_RMS_NORM_EPSILON, MOSS_TD_ROPE_THETA};

/// Growing-graph prefill segment width. A
/// prompt longer than this is fed to the decoder in segments of this many
/// tokens so the attention working set stays `chunk x total` instead of
/// `total x total`. Chosen above every sub-40s clip's prompt length so short
/// audio (jfk/en_zh and the 40s regression clip) keeps the byte-for-byte
/// single-shot path, while a multi-minute prompt still splits into a handful of
/// segments that fit a modest memory budget.
const MOSS_TD_PREFILL_CHUNK_TOKENS: usize = 512;

#[derive(Debug, Error)]
pub(crate) enum MossTdDecoderError {
    #[error("moss-transcribe-diarize decoder graph failed: {reason}")]
    GraphFailed { reason: String },
    #[error("moss-transcribe-diarize decoder logits head failed: {reason}")]
    LogitsHeadFailed { reason: String },
}

/// One prepared decoder owner; the session borrows its compiled graph and tables.
pub(crate) struct MossTdDecoderRuntime {
    whole_decoder: LlmWholeDecoderGraphExecutor,
    logits_head: Arc<LlmLogitsHead>,
    logits_runtime: LlmLogitsHeadRuntime,
    token_embedding: Arc<MappedTokenEmbeddingTable>,
}

impl MossTdDecoderRuntime {
    pub(crate) fn resident_system_memory_bytes(&self) -> Result<u64, String> {
        crate::models::runtime_memory::checked_bytes(
            [
                self.whole_decoder.retained_system_memory_bytes()?,
                self.logits_head.retained_system_memory_bytes()?,
                self.token_embedding.retained_system_memory_bytes()?,
            ],
            "MOSS decoder owner",
        )
    }

    pub(crate) fn new_with_prepared_state_from_preflight(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        decoder_plan: Arc<QwenWholeDecoderPlan>,
        logits_head: Arc<LlmLogitsHead>,
        token_embedding: Arc<MappedTokenEmbeddingTable>,
        graph_config: crate::ggml_runtime::GgmlCpuGraphConfig,
        resolved_runtime: ResolvedFamilyRuntimeInput,
    ) -> Result<Self, MossTdDecoderError> {
        // Structural Prepared Graph Plan adoption: host prepare already owns
        // the typed plan and compiles through the shared seam (same entry
        // FunASR-Nano uses). Performance remains an evidence-only claim.
        let whole_decoder =
            compile_qwen_whole_decoder_graph_from_prepared_plan_with_config_and_native_gqa(
                QwenPreparedDecoderGraphCompileRequest {
                    plan: &decoder_plan,
                    preflight,
                    rms_norm_epsilon: MOSS_TD_RMS_NORM_EPSILON,
                    fused_logits_head: logits_head.fused_top1_spec(),
                    token_embedding: token_embedding.device_graph_spec(),
                    resolved_runtime,
                },
                graph_config,
            )
            .map_err(|error| MossTdDecoderError::GraphFailed {
                reason: error.to_string(),
            })?;
        let logits_runtime = logits_head
            .new_runtime_with_graph_config(graph_config)
            .map_err(|error| MossTdDecoderError::LogitsHeadFailed {
                reason: error.to_string(),
            })?;
        Ok(Self {
            whole_decoder,
            logits_head,
            logits_runtime,
            token_embedding,
        })
    }

    #[cfg(test)]
    pub(super) fn with_test_kv_cache_policy(
        mut self,
        policy: Option<crate::nn::decoder::LlmKvCachePolicy>,
    ) -> Result<Self, MossTdDecoderError> {
        if let Some(policy) = policy {
            self.whole_decoder
                .set_kv_cache_policy(policy)
                .map_err(|error| MossTdDecoderError::GraphFailed {
                    reason: error.to_string(),
                })?;
        }
        Ok(self)
    }

    /// Frees this decoder's per-token grow-to-fit host step buffer. Call
    /// after every decode, right before this runtime goes back into
    /// `executor.rs`'s owner-actor checkout pool -- without it, a session-
    /// scoped allocation sized for one utterance would otherwise ride along
    /// on the cached runtime into the next, unrelated request. Mirrors
    /// `qwen::ggml_executor`'s identical call around its own resident
    /// whole-decoder cache.
    pub(crate) fn release_session_scoped_buffers(&mut self) {
        self.whole_decoder.release_session_scoped_buffers();
    }

    pub(crate) fn serial_session<'a>(
        &'a mut self,
        prompt: LlmPromptTokenInput,
        capacity: LlmKvCacheCapacity,
        control: &'a crate::api::backend::TranscriptionControl,
    ) -> Result<
        SerialDecodeSession<'a>,
        crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeError,
    > {
        let prefill = if self.whole_decoder.supports_graph_reuse() {
            LlmSerialPrefill::Resident
        } else if self.whole_decoder.uses_native_gqa() {
            LlmSerialPrefill::Chunked {
                limit: MOSS_TD_PREFILL_CHUNK_TOKENS,
                even: false,
            }
        } else {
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
                rope_theta: MOSS_TD_ROPE_THETA,
                prefill,
                allow_top1: true,
                profile: None,
            },
        )
    }
}
