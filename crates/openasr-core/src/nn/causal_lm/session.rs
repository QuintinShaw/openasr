//! One autoregressive sequence over the admitted decoder and its KV policy.

use super::{
    FreshSlotKv, LlmSerialPrefill, Qwen3AsrKvCacheCapacity, Qwen3AsrLlmLogitsHead,
    Qwen3AsrLlmLogitsHeadRuntime, Qwen3AsrLlmWholeDecoderGraphExecutor, Qwen3AsrPromptTokenInput,
    SlotId, build_qwen3_prompt_embeddings_with_audio_positions,
};
use crate::api::backend::TranscriptionControl;
use crate::ggml_runtime::{GgmlCpuGraphError, GgmlSelectionEvidenceRef};
use crate::models::mapped_token_embedding::MappedTokenEmbeddingTable;
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeStepExecutor, Seq2SeqGreedyDecodeStepInput,
    Seq2SeqGreedyDecodeStepLogitsOutput,
};
use std::time::Instant;

pub(crate) struct SerialDecodeOptions {
    pub(crate) rope_theta: f32,
    pub(crate) prefill: LlmSerialPrefill,
    /// The consumer must not require full logits, e.g. for phrase bias.
    pub(crate) allow_top1: bool,
    pub(crate) profile: Option<&'static str>,
}

pub(crate) struct SerialDecodeSession<'a> {
    decoder: &'a mut Qwen3AsrLlmWholeDecoderGraphExecutor,
    head: &'a Qwen3AsrLlmLogitsHead,
    logits: &'a mut Qwen3AsrLlmLogitsHeadRuntime,
    embedding: &'a MappedTokenEmbeddingTable,
    prompt: Option<Qwen3AsrPromptTokenInput>,
    prompt_len: usize,
    capacity: Qwen3AsrKvCacheCapacity,
    fresh_kv: Option<FreshSlotKv>,
    control: &'a TranscriptionControl,
    options: SerialDecodeOptions,
}

impl<'a> SerialDecodeSession<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        decoder: &'a mut Qwen3AsrLlmWholeDecoderGraphExecutor,
        head: &'a Qwen3AsrLlmLogitsHead,
        logits: &'a mut Qwen3AsrLlmLogitsHeadRuntime,
        embedding: &'a MappedTokenEmbeddingTable,
        prompt: Qwen3AsrPromptTokenInput,
        capacity: Qwen3AsrKvCacheCapacity,
        control: &'a TranscriptionControl,
        options: SerialDecodeOptions,
    ) -> Result<Self, Seq2SeqGreedyDecodeError> {
        // Fixed-span graphs retain their own single buffer across requests.
        let fresh_kv = (options.prefill != LlmSerialPrefill::Resident)
            .then(|| decoder.new_fresh_slot_kv(SlotId::SINGLE, capacity.logical_positions()))
            .transpose()
            .map_err(map_graph_error)?;
        Ok(Self {
            decoder,
            head,
            logits,
            embedding,
            prompt_len: prompt.token_ids.len(),
            prompt: Some(prompt),
            capacity,
            fresh_kv,
            control,
            options,
        })
    }

    fn prefill_hidden(
        &mut self,
        prompt: Qwen3AsrPromptTokenInput,
    ) -> Result<Vec<f32>, Seq2SeqGreedyDecodeError> {
        let theta = self.options.rope_theta;
        let span = self.capacity.resident_positions();
        if self.decoder.supports_device_token_embedding() {
            return self
                .decoder
                .run_token_prefill_into_reused(
                    &prompt.token_ids,
                    &prompt.audio_rows,
                    &prompt.audio_positions,
                    span,
                    theta,
                    self.control,
                )
                .map_err(map_graph_error);
        }
        let rows = self
            .embedding
            .gather_rows(&prompt.token_ids)
            .map_err(step_error)?;
        let embedded = build_qwen3_prompt_embeddings_with_audio_positions(
            self.prompt_len,
            &prompt.audio_positions,
            self.decoder.dims.d_model,
            rows,
            &prompt.audio_rows,
        )
        .map_err(step_error)?;
        let Some(slot) = self.fresh_kv.as_mut() else {
            return self
                .decoder
                .run_prefill_into_reused_batched(
                    &embedded.token_major_values,
                    self.prompt_len,
                    1,
                    span,
                    theta,
                    self.control,
                )
                .map(|step| step.hidden)
                .map_err(map_graph_error);
        };
        let d_model = self.decoder.dims.d_model;
        let mut last = None;
        for rows in self.options.prefill.growing_chunks(self.prompt_len) {
            ensure_prefill_chunk_not_canceled(self.control)?;
            let start = profile_start(self.options.profile);
            let hidden = &embedded.token_major_values[rows.start * d_model..rows.end * d_model];
            let step = self
                .decoder
                .run_fresh_slot(slot, SlotId::SINGLE, rows.start, hidden, false, theta)
                .map_err(map_graph_error)?;
            if let Some((label, start)) = start {
                eprintln!(
                    "{label}: stage=prefill_chunk position_offset={} chunk_len={} total_us={}",
                    rows.start,
                    rows.len(),
                    start.elapsed().as_micros()
                );
            }
            last = Some(step.hidden);
        }
        last.ok_or_else(|| step_error("prefill produced no final hidden state"))
    }

    fn step_token(
        &mut self,
        token: u32,
        position: usize,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let theta = self.options.rope_theta;
        let span = self.capacity.resident_positions();
        let start = profile_start(self.options.profile);
        let step = if self.decoder.supports_device_token_embedding() {
            if self.options.allow_top1 && self.decoder.supports_fused_top1() {
                let step = self
                    .decoder
                    .run_token_step_reused_batched_top1(&[token], &[position], theta, span)
                    .map_err(map_graph_error)?;
                return Ok(token_hint(step.token_id));
            }
            self.decoder
                .run_token_step_reused_batched(&[token], &[position], theta, span)
        } else {
            let hidden = self.embedding.gather_rows(&[token]).map_err(step_error)?;
            match self.fresh_kv.as_mut() {
                Some(slot) => self.decoder.run_fresh_slot(
                    slot,
                    SlotId::SINGLE,
                    position,
                    &hidden,
                    true,
                    theta,
                ),
                None => self
                    .decoder
                    .run_single_slot_hidden_reused(&hidden, position, theta, span),
            }
        }
        .map_err(map_graph_error)?;
        if let Some((label, start)) = start {
            eprintln!(
                "{label}: cache_position={position} total_us={} build_us={} compute_us={}",
                start.elapsed().as_micros(),
                step.build_micros,
                step.compute_micros
            );
        }
        self.step_output(&step.hidden, step.fused_logits)
    }

    fn step_output(
        &mut self,
        hidden: &[f32],
        fused: Option<Vec<f32>>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let logits = match fused {
            Some(logits) => logits,
            None => self
                .logits
                .compute_logits_for_last_hidden(self.head, hidden)
                .map_err(step_error)?,
        };
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits,
            greedy_token_hint: None,
        })
    }
}

impl Seq2SeqGreedyDecodeStepExecutor for SerialDecodeSession<'_> {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        if let Some(prompt) = self.prompt.take() {
            let start = profile_start(self.options.profile);
            let hidden = self.prefill_hidden(prompt)?;
            if let Some((label, start)) = start {
                eprintln!(
                    "{label}: stage=prefill_prompt_total total_us={}",
                    start.elapsed().as_micros()
                );
            }
            if self.fresh_kv.is_none()
                && self.options.allow_top1
                && let Some(token) = self
                    .decoder
                    .fused_logits_top1_from_hidden(&hidden)
                    .map_err(map_graph_error)?
            {
                return Ok(token_hint(token));
            }
            return self.step_output(&hidden, None);
        }
        let token = input
            .generated_tokens
            .last()
            .copied()
            .ok_or_else(|| step_error("generated token history is unexpectedly empty"))?;
        let position = self
            .prompt_len
            .checked_add(input.generated_tokens.len() - 1)
            .ok_or_else(|| step_error("decode cache position overflowed"))?;
        self.step_token(token, position)
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.decoder
            .take_fused_compute_evidence()
            .or_else(|| self.logits.take_compute_evidence())
    }
}

fn token_hint(token: u32) -> Seq2SeqGreedyDecodeStepLogitsOutput {
    Seq2SeqGreedyDecodeStepLogitsOutput {
        logits: Vec::new(),
        greedy_token_hint: Some(token),
    }
}

fn profile_start(label: Option<&'static str>) -> Option<(&'static str, Instant)> {
    label.map(|label| (label, Instant::now()))
}

pub(crate) fn ensure_prefill_chunk_not_canceled(
    control: &TranscriptionControl,
) -> Result<(), Seq2SeqGreedyDecodeError> {
    if control.is_canceled() {
        Err(Seq2SeqGreedyDecodeError::Canceled)
    } else {
        Ok(())
    }
}

pub(crate) fn map_graph_error(error: GgmlCpuGraphError) -> Seq2SeqGreedyDecodeError {
    match error {
        GgmlCpuGraphError::Canceled => Seq2SeqGreedyDecodeError::Canceled,
        other => step_error(other),
    }
}

fn step_error(reason: impl ToString) -> Seq2SeqGreedyDecodeError {
    Seq2SeqGreedyDecodeError::DecoderStepFailed {
        reason: reason.to_string(),
    }
}
