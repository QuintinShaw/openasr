//! Granite Speech decode-step executors: wire an incremental-KV
//! `decode_session::GraniteSpeechDecodeSession` into the shared greedy-decode
//! driver (`seq2seq_greedy_decode::run_seq2seq_greedy_decode_loop_with_adapter_v0`,
//! reached the same way every other builtin family reaches it -- see
//! `AGENTS.md`'s "one greedy decode driver" invariant). This module never
//! picks a token itself; `decode_step_logits` only returns a logits row, and
//! the shared driver owns argmax, suppression, stop-token, and the
//! degenerate-loop guard.
//!
//! Incremental KV cache: the first `decode_step_logits` call prefills the whole
//! prompt into a persistent session (seeding every layer's K/V); each later call
//! computes Q/K/V for only the newly generated token, appends its K/V, and
//! attends the single new query against the full cached history (see
//! `decode_session`). This is the same incremental-decode shape every other
//! autoregressive family here already uses (qwen `LlmLayerKvCacheState`,
//! firered-llm, cohere), and it replaces the earlier
//! recompute-the-entire-prefix-every-step path that was `O(n^2)` in decoded
//! length (~430x realtime for the 2B Granite decoder). The session's outputs are
//! bit-identical to that full recompute -- proven by
//! `decode_session`'s `granite_incremental_decode_matches_full_recompute_bit_exact`.

use crate::ggml_runtime::GgmlSelectionEvidenceRef;
use crate::models::mapped_token_embedding::{MappedTokenEmbeddingError, MappedTokenEmbeddingTable};
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeStepExecutor, Seq2SeqGreedyDecodeStepInput,
    Seq2SeqGreedyDecodeStepLogitsOutput,
};

use super::decode_session::{GraniteSpeechDecodeSession, GraniteSpeechKvCacheCapacity};
use super::decoder_graph::GraniteSpeechDecoderError;
use super::prompt::{
    GRANITE_SPEECH_AUDIO_TOKEN_ID, materialize_audio_prompt_embeddings_from_mapped_table,
};

fn map_step_error(
    step_index: usize,
    label: &'static str,
) -> impl Fn(GraniteSpeechDecoderError) -> Seq2SeqGreedyDecodeError {
    move |error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
        reason: format!("granite-speech {label} decoder step {step_index}: {error}"),
    }
}

fn map_embedding_error(
    step_index: usize,
) -> impl Fn(MappedTokenEmbeddingError) -> Seq2SeqGreedyDecodeError {
    move |error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
        reason: format!(
            "granite-speech audio decoder step {step_index} token embedding gather failed: {error}"
        ),
    }
}

/// Assert the shared greedy driver is calling us in the strict incremental
/// order the KV cache session assumes: step 0 with no generated tokens (prefill
/// covers the prompt), then exactly one new token per step. Fails closed rather
/// than silently returning stale logits if that invariant is ever violated.
fn incremental_new_token(
    session: &GraniteSpeechDecodeSession,
    prompt_len: usize,
    input: &Seq2SeqGreedyDecodeStepInput<'_>,
) -> Result<u32, Seq2SeqGreedyDecodeError> {
    let expected_cached = prompt_len + input.generated_tokens.len().saturating_sub(1);
    let new_token = input.generated_tokens.last().copied();
    match new_token {
        Some(token) if session.cached_positions() == expected_cached => Ok(token),
        _ => Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
            reason: format!(
                "granite-speech decoder step {} out of incremental order: cached {} positions, \
                 {} generated tokens, prompt {}",
                input.step_index,
                session.cached_positions(),
                input.generated_tokens.len(),
                prompt_len
            ),
        }),
    }
}

/// Keep-quantized audio-prompt step executor that drives a **cross-request
/// resident** [`GraniteSpeechDecodeSession`] (owned by
/// `executor::GraniteSpeechPreparedRuntime`, checked out from the admitted
/// resident actor pool) instead of building one per request. The session's heavy
/// state -- the graph runner, the mmap'd loaded weight context, and its
/// zero-copy bound decoder weights -- is already built and reused; this
/// executor only prefills the per-request audio-spliced prompt on the first
/// step (the session was released to `prefilled = false` with empty K/V before
/// being cached, so `prefill` starts clean) and advances the KV cache one token
/// per subsequent step. `embedding_table` is the compact mmap-backed row
/// gatherer borrowed disjointly from the same prepared runtime as `session`.
/// Only one generated-token row is materialized per step.
pub(crate) struct GraniteSpeechResidentAudioDecodeStepExecutor<'s> {
    session: &'s mut GraniteSpeechDecodeSession,
    embedding_table: &'s MappedTokenEmbeddingTable,
    initial_prompt_token_ids: Vec<u32>,
    initial_audio_embeddings: Vec<f32>,
    prompt_len: usize,
    prefilled: bool,
    capacity: GraniteSpeechKvCacheCapacity,
}

impl<'s> GraniteSpeechResidentAudioDecodeStepExecutor<'s> {
    pub(crate) fn new(
        session: &'s mut GraniteSpeechDecodeSession,
        embedding_table: &'s MappedTokenEmbeddingTable,
        initial_prompt_token_ids: Vec<u32>,
        initial_audio_embeddings: Vec<f32>,
        capacity: GraniteSpeechKvCacheCapacity,
    ) -> Self {
        Self {
            session,
            embedding_table,
            initial_prompt_token_ids,
            initial_audio_embeddings,
            prompt_len: 0,
            prefilled: false,
            capacity,
        }
    }
}

impl Seq2SeqGreedyDecodeStepExecutor for GraniteSpeechResidentAudioDecodeStepExecutor<'_> {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        // Steps after the first advance the resident session by one token.
        if self.prefilled {
            let new_token = incremental_new_token(self.session, self.prompt_len, &input)?;
            if let Some(output) = self
                .session
                .decode_step_from_token_id(new_token)
                .map_err(map_step_error(input.step_index, "audio"))?
            {
                return Ok(output);
            }
            let embedding = self
                .embedding_table
                .gather_rows(&[new_token])
                .map_err(map_embedding_error(input.step_index))?;
            let logits = self
                .session
                .decode_step_from_embedding(&embedding)
                .map_err(map_step_error(input.step_index, "audio"))?;
            return Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                logits,
                greedy_token_hint: None,
            });
        }

        // First call: the accelerated resident path gathers token rows and
        // splices audio rows in the same graph that seeds K/V. CPU/scheduler
        // runners retain the exact mapped-table host oracle as a lazy fallback.
        if input.initial_prompt_tokens != self.initial_prompt_token_ids {
            return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: "granite-speech initial prompt tokens changed before prefill".to_string(),
            });
        }
        let audio_positions = self
            .initial_prompt_token_ids
            .iter()
            .enumerate()
            .filter_map(|(position, &token_id)| {
                (token_id == GRANITE_SPEECH_AUDIO_TOKEN_ID).then_some(position)
            })
            .collect::<Vec<_>>();
        let output = match self
            .session
            .prefill_token_ids_with_audio(
                &self.initial_prompt_token_ids,
                &self.initial_audio_embeddings,
                &audio_positions,
                self.capacity,
            )
            .map_err(map_step_error(input.step_index, "audio"))?
        {
            Some(output) => output,
            None => {
                let prompt_embeddings = materialize_audio_prompt_embeddings_from_mapped_table(
                    self.session.config(),
                    self.embedding_table,
                    &self.initial_prompt_token_ids,
                    &self.initial_audio_embeddings,
                )
                .map_err(|error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!(
                        "granite-speech audio decoder step {} prompt embedding fallback failed: {error}",
                        input.step_index
                    ),
                })?;
                let logits = self
                    .session
                    .prefill(
                        &prompt_embeddings,
                        self.initial_prompt_token_ids.len(),
                        self.capacity,
                    )
                    .map_err(map_step_error(input.step_index, "audio"))?;
                Seq2SeqGreedyDecodeStepLogitsOutput {
                    logits,
                    greedy_token_hint: None,
                }
            }
        };
        self.prompt_len = self.initial_prompt_token_ids.len();
        self.prefilled = true;
        Ok(output)
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.session.take_compute_evidence()
    }
}
