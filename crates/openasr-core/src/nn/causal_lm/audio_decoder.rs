//! Execution shared by the single-prompt Qwen audio decoders.
//!
//! The owning family binds the decoder contract. This module owns graph
//! materialization, KV lifetime, audio prefill and incremental token steps.
//! Prompt assembly, policy choice and tokenization stay with each family.

use super::{
    LlmSerialPrefill, Qwen3AsrHostKvCacheOwner, Qwen3AsrHostKvMode, Qwen3AsrKvCacheCapacity,
    Qwen3AsrLayerKvCacheState, Qwen3AsrLlmLogitsHead, Qwen3AsrLlmLogitsHeadRuntime,
    Qwen3AsrLlmWholeDecoderGraphExecutor, Qwen3AsrPromptEmbeddings, Qwen3AsrPromptTokenInput,
    QwenDecoderContractGeometry, QwenDecoderTailLoadError, SerialDecodeOptions,
    SerialDecodeSession, build_qwen3_prompt_embeddings_with_audio_positions,
};
use crate::api::backend::TranscriptionControl;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlSelectionEvidenceRef};
use crate::models::mapped_token_embedding::MappedTokenEmbeddingTable;
use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeError;
use std::sync::Arc;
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

pub(crate) trait LegacyAudioDecoderMetadata: AudioDecoderMetadata {
    const HOST_KV_LABEL: &'static str;

    fn geometry(&self) -> QwenDecoderContractGeometry;
}

#[derive(Debug, Error)]
pub(crate) enum AudioDecoderError {
    #[error("{0} tensor read failed: {1}")]
    TensorReadFailed(&'static str, String),
    #[error("{0} graph failed: {1}")]
    GraphFailed(&'static str, String),
    #[error("{0} token-embedding gather failed: {1}")]
    TokenEmbeddingFailed(&'static str, String),
    #[error("{0} prompt embedding failed: {1}")]
    PromptEmbeddingFailed(&'static str, String),
    #[error("{0} logits head failed: {1}")]
    LogitsHeadFailed(&'static str, String),
    #[error("{0} KV cache write failed: {1}")]
    KvCacheFailed(&'static str, String),
    #[error("{0} prefill produced no final hidden state")]
    EmptyPrefillOutput(&'static str),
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

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.whole_decoder
            .take_fused_compute_evidence()
            .or_else(|| self.logits_runtime.take_compute_evidence())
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

impl<M: LegacyAudioDecoderMetadata> QwenAudioDecoder<M> {
    pub(crate) fn greedy_steps(
        &mut self,
        prompt_input: Qwen3AsrPromptTokenInput,
        kv_capacity: Qwen3AsrKvCacheCapacity,
        control: Arc<TranscriptionControl>,
    ) -> Result<AudioGreedySteps<'_, M>, String> {
        let layer_kv_caches = self.new_kv_caches(kv_capacity)?;
        Ok(AudioGreedySteps {
            decoder: self,
            layer_kv_caches,
            kv_capacity,
            cache_prompt_tokens: prompt_input.token_ids.len(),
            prompt_input: Some(prompt_input),
            control,
        })
    }

    /// Host history is sized to the current invocation's exact logical bound.
    /// The stable session reserve is carried separately into the reusable GPU
    /// graph, so changing chunk length within one envelope neither inflates
    /// host memory nor rebuilds the resident graph.
    fn new_kv_caches(
        &self,
        capacity: Qwen3AsrKvCacheCapacity,
    ) -> Result<Qwen3AsrHostKvCacheOwner, String> {
        let geometry = self.metadata.geometry();
        let host = self.whole_decoder.kv_cache_spec().host;
        let mode = if self.whole_decoder.supports_graph_reuse() {
            Qwen3AsrHostKvMode::ResidentOnly
        } else {
            Qwen3AsrHostKvMode::Materialized
        };
        Qwen3AsrHostKvCacheOwner::try_new(
            M::HOST_KV_LABEL,
            geometry.n_layers,
            capacity,
            geometry.n_kv_heads,
            geometry.head_dim,
            host,
            mode,
        )
    }

    fn gather_token_embedding(&self, token_id: u32) -> Result<Vec<f32>, AudioDecoderError> {
        self.token_embedding
            .gather_rows(&[token_id])
            .map_err(|error| {
                AudioDecoderError::TokenEmbeddingFailed(M::COMPONENT, error.to_string())
            })
    }

    /// Run the entire ChatML+speech prompt as one causal prefill, seeding
    /// `layer_kv_caches` with every prompt token's K/V (unless the
    /// graph-reuse path handles it, see below), and return the logits row
    /// for the token immediately following the prompt (i.e. the first
    /// generated token's distribution) -- mirrors `qwen::ggml_executor`'s
    /// `write_prefill_step_outputs_and_compute_last_logits`.
    ///
    /// On a backend that supports persistent decode-graph reuse (Metal/
    /// single-GPU), this runs the prompt through
    /// `run_prefill_auto_last_hidden` instead of the bulk `run_prefill`
    /// below: `decode_step` reuses that same persistent graph, and it can
    /// only see a prompt token's K/V if the prompt flowed through it too
    /// (see that method's doc comment) -- prefilling in bulk and decoding
    /// via reuse would silently attend over an empty KV history for the
    /// whole prompt span.
    fn prefill(
        &mut self,
        prompt_embeddings: &Qwen3AsrPromptEmbeddings,
        layer_kv_caches: &mut [Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
        control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    ) -> Result<AudioStepOutput, AudioDecoderError> {
        let token_count = prompt_embeddings.token_count;
        if let Some(final_hidden) = self
            .whole_decoder
            .run_prefill_auto_last_hidden(
                &prompt_embeddings.token_major_values,
                token_count,
                layer_kv_caches,
                capacity,
                self.metadata.rope_theta(),
                control,
            )
            .map_err(|error| AudioDecoderError::GraphFailed(M::COMPONENT, error.to_string()))?
        {
            return self.auto_prefill_output(&final_hidden);
        }
        let step = self
            .whole_decoder
            .run_prefill(
                &prompt_embeddings.token_major_values,
                token_count,
                self.metadata.rope_theta(),
            )
            .map_err(|error| AudioDecoderError::GraphFailed(M::COMPONENT, error.to_string()))?;
        let final_hidden = self.write_prefill_outputs(0, token_count, &step, layer_kv_caches)?;
        self.prefill_logits(&final_hidden)
    }

    fn auto_prefill_output(
        &mut self,
        hidden: &[f32],
    ) -> Result<AudioStepOutput, AudioDecoderError> {
        if let Some(token_id) = self
            .whole_decoder
            .fused_logits_top1_from_hidden(hidden)
            .map_err(|error| AudioDecoderError::GraphFailed(M::COMPONENT, error.to_string()))?
        {
            return Ok(AudioStepOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(token_id),
            });
        }
        self.prefill_logits(hidden)
    }

    fn prefill_logits(&mut self, hidden: &[f32]) -> Result<AudioStepOutput, AudioDecoderError> {
        Ok(AudioStepOutput {
            logits: self.compute_logits(hidden)?,
            greedy_token_hint: None,
        })
    }

    /// Keep canonical token lookup and audio-row replacement on the selected
    /// direct GPU backend. CPU/scheduler lanes lazily materialize the same
    /// prompt through the existing host table and fall back to [`Self::prefill`].
    fn prefill_token_ids_with_audio(
        &mut self,
        prompt: &Qwen3AsrPromptTokenInput,
        layer_kv_caches: &mut [Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
        control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    ) -> Result<AudioStepOutput, AudioDecoderError> {
        let Qwen3AsrPromptTokenInput {
            token_ids,
            audio_rows,
            audio_positions,
        } = prompt;
        if let Some(final_hidden) = self
            .whole_decoder
            .run_token_prefill_auto_last_hidden(
                token_ids,
                audio_rows,
                audio_positions,
                layer_kv_caches,
                capacity,
                self.metadata.rope_theta(),
                control,
            )
            .map_err(|error| AudioDecoderError::GraphFailed(M::COMPONENT, error.to_string()))?
        {
            return self.auto_prefill_output(&final_hidden);
        }
        let token_rows = self
            .token_embedding
            .gather_rows(token_ids)
            .map_err(|error| {
                AudioDecoderError::TokenEmbeddingFailed(M::COMPONENT, error.to_string())
            })?;
        let prompt = build_qwen3_prompt_embeddings_with_audio_positions(
            token_ids.len(),
            audio_positions,
            self.metadata.geometry().d_model,
            token_rows,
            audio_rows,
        )
        .map_err(|error| {
            AudioDecoderError::PromptEmbeddingFailed(M::COMPONENT, error.to_string())
        })?;
        self.prefill(&prompt, layer_kv_caches, capacity, control)
    }

    /// Run one incremental decode step for `token_id` at `cache_position`
    /// (the position this token's own K/V will occupy), updating
    /// `layer_kv_caches`, and return the logits row for the NEXT token.
    fn decode_step(
        &mut self,
        token_id: u32,
        cache_position: usize,
        layer_kv_caches: &mut [Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
    ) -> Result<Vec<f32>, AudioDecoderError> {
        let geometry = self.metadata.geometry();
        let device_step = self
            .whole_decoder
            .run_token_step_auto(
                token_id,
                cache_position,
                layer_kv_caches,
                capacity,
                self.metadata.rope_theta(),
            )
            .map_err(|error| AudioDecoderError::GraphFailed(M::COMPONENT, error.to_string()))?;
        let step = match device_step {
            Some(step) => step,
            None => {
                let hidden = self.gather_token_embedding(token_id)?;
                self.whole_decoder
                    .run_step_auto(
                        &hidden,
                        cache_position,
                        layer_kv_caches,
                        capacity,
                        self.metadata.rope_theta(),
                    )
                    .map_err(|error| {
                        AudioDecoderError::GraphFailed(M::COMPONENT, error.to_string())
                    })?
            }
        };
        Self::write_layer_kv(
            cache_position,
            1,
            &step.layer_kv,
            geometry.n_kv_heads * geometry.head_dim,
            layer_kv_caches,
        )?;
        if let Some(logits) = step.fused_logits {
            return Ok(logits);
        }
        self.compute_logits(&step.hidden)
    }

    fn compute_logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>, AudioDecoderError> {
        self.logits_runtime
            .compute_logits_for_last_hidden(&self.logits_head, hidden)
            .map_err(|error| AudioDecoderError::LogitsHeadFailed(M::COMPONENT, error.to_string()))
    }

    /// Only a graph supporting both device token lookup and fused selection
    /// can replace the host logits step. The decode policy validates the hint.
    fn decode_step_reused_top1(
        &mut self,
        token_id: u32,
        cache_position: usize,
        layer_kv_caches: &[Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
    ) -> Result<Option<u32>, AudioDecoderError> {
        if !self.whole_decoder.supports_device_token_embedding()
            || !self.whole_decoder.supports_fused_top1()
        {
            return Ok(None);
        }
        if layer_kv_caches.is_empty() {
            return Err(AudioDecoderError::KvCacheFailed(
                M::COMPONENT,
                format!("{} has no layer KV caches", M::COMPONENT),
            ));
        }
        let step = self
            .whole_decoder
            .run_token_step_reused_batched_top1(
                &[token_id],
                &[cache_position],
                self.metadata.rope_theta(),
                capacity.resident_positions(),
            )
            .map_err(|error| AudioDecoderError::GraphFailed(M::COMPONENT, error.to_string()))?;
        Ok(Some(step.token_id))
    }

    fn write_prefill_outputs(
        &self,
        position_offset: usize,
        token_count: usize,
        step: &super::Qwen3AsrLlmWholeStepOutput,
        layer_kv_caches: &mut [Qwen3AsrLayerKvCacheState],
    ) -> Result<Vec<f32>, AudioDecoderError> {
        let geometry = self.metadata.geometry();
        let kv_row_width = geometry.n_kv_heads * geometry.head_dim;
        Self::write_layer_kv(
            position_offset,
            token_count,
            &step.layer_kv,
            kv_row_width,
            layer_kv_caches,
        )?;
        let hidden_size = geometry.d_model;
        let final_hidden_start = token_count
            .checked_sub(1)
            .and_then(|position| position.checked_mul(hidden_size))
            .ok_or(AudioDecoderError::EmptyPrefillOutput(M::COMPONENT))?;
        let final_hidden_end = final_hidden_start
            .checked_add(hidden_size)
            .ok_or(AudioDecoderError::EmptyPrefillOutput(M::COMPONENT))?;
        step.hidden
            .get(final_hidden_start..final_hidden_end)
            .map(<[f32]>::to_vec)
            .ok_or(AudioDecoderError::EmptyPrefillOutput(M::COMPONENT))
    }

    /// A reused graph holds its KV on device and emits no host rows.
    fn write_layer_kv(
        position_offset: usize,
        token_count: usize,
        layer_kv: &[(Vec<f32>, Vec<f32>)],
        kv_row_width: usize,
        layer_kv_caches: &mut [Qwen3AsrLayerKvCacheState],
    ) -> Result<(), AudioDecoderError> {
        if layer_kv.is_empty() {
            return Ok(());
        }
        if layer_kv.len() != layer_kv_caches.len() {
            return Err(AudioDecoderError::KvCacheFailed(
                M::COMPONENT,
                "layer-KV count mismatch".to_string(),
            ));
        }
        for token_position in 0..token_count {
            let absolute_position = position_offset + token_position;
            let row_start = token_position * kv_row_width;
            let row_end = row_start + kv_row_width;
            for (layer_index, (projected_k, projected_v)) in layer_kv.iter().enumerate() {
                let key_row = projected_k.get(row_start..row_end).ok_or_else(|| {
                    AudioDecoderError::KvCacheFailed(
                        M::COMPONENT,
                        "K row out of bounds".to_string(),
                    )
                })?;
                let value_row = projected_v.get(row_start..row_end).ok_or_else(|| {
                    AudioDecoderError::KvCacheFailed(
                        M::COMPONENT,
                        "V row out of bounds".to_string(),
                    )
                })?;
                layer_kv_caches[layer_index]
                    .write(absolute_position, key_row, value_row)
                    .map_err(|reason| AudioDecoderError::KvCacheFailed(M::COMPONENT, reason))?;
            }
        }
        Ok(())
    }
}
pub(crate) struct AudioGreedySteps<'a, M> {
    decoder: &'a mut QwenAudioDecoder<M>,
    layer_kv_caches: Qwen3AsrHostKvCacheOwner,
    kv_capacity: Qwen3AsrKvCacheCapacity,
    prompt_input: Option<Qwen3AsrPromptTokenInput>,
    cache_prompt_tokens: usize,
    /// Explicit cancel/pause/resume control for this decode -- never a
    /// thread-local. See [`crate::RequestExecutionContext`].
    control: Arc<crate::api::backend::TranscriptionControl>,
}

impl<M: LegacyAudioDecoderMetadata> AudioGreedySteps<'_, M> {
    pub(crate) fn next_logits(
        &mut self,
        generated_tokens: &[u32],
    ) -> Result<AudioStepOutput, String> {
        if let Some(prompt_input) = self.prompt_input.take() {
            return self
                .decoder
                .prefill_token_ids_with_audio(
                    &prompt_input,
                    &mut self.layer_kv_caches,
                    self.kv_capacity,
                    &self.control,
                )
                .map_err(|error| error.to_string());
        }
        let last_token = generated_tokens.last().copied().ok_or_else(|| {
            format!(
                "{} generated token history is unexpectedly empty",
                M::FAMILY
            )
        })?;
        let cache_position = self
            .cache_prompt_tokens
            .checked_add(generated_tokens.len())
            .and_then(|total| total.checked_sub(1))
            .ok_or_else(|| format!("{} decode cache position underflowed", M::FAMILY))?;
        if let Some(token_id) = self
            .decoder
            .decode_step_reused_top1(
                last_token,
                cache_position,
                &self.layer_kv_caches,
                self.kv_capacity,
            )
            .map_err(|error| error.to_string())?
        {
            return Ok(AudioStepOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(token_id),
            });
        }
        let logits = self
            .decoder
            .decode_step(
                last_token,
                cache_position,
                &mut self.layer_kv_caches,
                self.kv_capacity,
            )
            .map_err(|error| error.to_string())?;
        Ok(AudioStepOutput {
            logits,
            greedy_token_hint: None,
        })
    }

    pub(crate) fn take_compute_evidence(
        &mut self,
    ) -> Option<crate::ggml_runtime::GgmlSelectionEvidenceRef> {
        self.decoder.take_compute_evidence()
    }
}

pub(crate) struct AudioStepOutput {
    pub(crate) logits: Vec<f32>,
    pub(crate) greedy_token_hint: Option<u32>,
}
