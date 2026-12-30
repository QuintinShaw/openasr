//! Shared full-logit batch steps. The family owns graph lifetime, cache shape and layer wiring.
use crate::ggml_runtime::{GgmlCpuGraphBuilder, GgmlCpuGraphError, GgmlCpuTensor};
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeStopReason, build_seq2seq_greedy_stop_token_ids,
};
use crate::models::seq2seq_serve_batch::{
    SERVE_BATCH_CANCEL_REASON, Seq2SeqServeBatchFamily, Seq2SeqServeRuntime, ServeBatchConfig,
    ServeBatchEngineRegistry,
};
use crate::models::serve_batch_env::serve_batch_select_and_apply_greedy_step;
use crate::nn::decoder::{
    Seq2SeqReusableDecodeGraph, build_fixed_kv_attention_mask_bits_for_sequences,
};

pub(crate) enum StepError {
    Invalid(String),
    Overflow,
    Build(&'static str, GgmlCpuGraphError),
    Execution(String),
}

fn build(step: &'static str) -> impl FnOnce(GgmlCpuGraphError) -> StepError {
    move |source| StepError::Build(step, source)
}

fn token_ids(tokens: &[u32]) -> Result<Vec<i32>, StepError> {
    tokens
        .iter()
        .map(|&token| {
            i32::try_from(token)
                .map_err(|_| StepError::Invalid(format!("token id {token} does not fit i32")))
        })
        .collect()
}

fn position_id(position: usize) -> Result<i32, StepError> {
    i32::try_from(position)
        .map_err(|_| StepError::Invalid(format!("decoder position {position} does not fit i32")))
}

pub(crate) struct BatchStep<'a> {
    tokens: Vec<i32>,
    positions: Vec<i32>,
    totals: &'a [usize],
}

impl<'a> BatchStep<'a> {
    pub(crate) fn new(
        family: &str,
        n_seq: usize,
        max: usize,
        tokens: &[u32],
        positions: &[usize],
        totals: &'a [usize],
    ) -> Result<Self, StepError> {
        if n_seq <= 1 {
            return Err(StepError::Invalid(format!(
                "batched {family} decode step requires n_seq > 1"
            )));
        }
        if tokens.len() != n_seq || positions.len() != n_seq || totals.len() != n_seq {
            return Err(StepError::Invalid(format!(
                "batched {family} decode inputs must have n_seq={n_seq} entries"
            )));
        }
        if positions.iter().any(|&p| p >= max) {
            return Err(StepError::Invalid(format!(
                "batched {family} decoder position exceeds max context {max}"
            )));
        }
        if totals.iter().any(|&t| t == 0 || t > max) {
            return Err(StepError::Invalid(format!(
                "batched {family} total token count must be in 1..={max}"
            )));
        }
        Ok(Self {
            tokens: token_ids(tokens)?,
            positions: positions
                .iter()
                .copied()
                .map(position_id)
                .collect::<Result<_, _>>()?,
            totals,
        })
    }

    pub(crate) fn run(
        self,
        reuse: &mut Seq2SeqReusableDecodeGraph,
        vocab: usize,
    ) -> Result<Vec<f32>, StepError> {
        let inputs = Inputs {
            token: reuse.token_id,
            row: reuse.row_index,
            position: reuse.position,
            mask: reuse.attention_mask,
        };
        let logits = reuse.logits;
        let len = output_len(vocab, reuse.n_seq)?;
        let mask =
            build_fixed_kv_attention_mask_bits_for_sequences(reuse.max_positions, self.totals)
                .map_err(build("reuse_batch_self_mask"))?;
        inputs.compute(
            reuse.builder(),
            logits,
            len,
            &self.tokens,
            &self.positions,
            &mask,
        )
    }
}

fn output_len(vocab: usize, n_seq: usize) -> Result<usize, StepError> {
    vocab.checked_mul(n_seq).ok_or(StepError::Overflow)
}

pub(crate) struct Prefill {
    tokens: Vec<i32>,
    positions: Vec<i32>,
    count: usize,
    n_seq: usize,
}

impl Prefill {
    pub(crate) fn new(
        family: &str,
        n_seq: usize,
        max: usize,
        prompt: &[u32],
    ) -> Result<Self, StepError> {
        let count = prompt.len();
        if n_seq <= 1 {
            return Err(StepError::Invalid(format!(
                "batched {family} prefill requires n_seq > 1"
            )));
        }
        if count == 0 {
            return Err(StepError::Invalid(format!(
                "batched {family} prefill token_count must be > 0"
            )));
        }
        if count > max {
            return Err(StepError::Invalid(format!(
                "batched {family} prefill token_count {count} exceeds max context {max}"
            )));
        }
        count.checked_mul(n_seq).ok_or(StepError::Overflow)?;
        let tokens = token_ids(prompt)?.repeat(n_seq);
        let positions = (0..tokens.len())
            .map(|i| position_id(i % count))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            tokens,
            positions,
            count,
            n_seq,
        })
    }

    pub(crate) fn inputs<'a>(
        &self,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        mask: GgmlCpuTensor<'a>,
    ) -> Result<Inputs<'a>, StepError> {
        let token = graph
            .new_tensor_1d_i32(self.tokens.len(), "prefill_token")
            .map_err(build("ggml_new_tensor_1d(prefill_token)"))?;
        let position = graph
            .new_tensor_1d_i32(self.tokens.len(), "prefill_position")
            .map_err(build("ggml_new_tensor_1d(prefill_position)"))?;
        let row = graph
            .new_tensor_4d_i32(self.count, 1, self.n_seq, 1, "prefill_row")
            .map_err(build("ggml_new_tensor_4d(prefill_row)"))?;
        for tensor in [token, position, row, mask] {
            graph
                .set_input(tensor)
                .map_err(build("ggml_set_input(prefill)"))?;
        }
        Ok(Inputs {
            token,
            position,
            row,
            mask,
        })
    }

    pub(crate) fn run<'a>(
        &self,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        inputs: Inputs<'a>,
        logits: GgmlCpuTensor<'a>,
        vocab: usize,
        mask: &[u16],
    ) -> Result<Vec<f32>, StepError> {
        let len = output_len(vocab, self.n_seq)?;
        graph
            .set_output(logits)
            .map_err(build("ggml_set_output(prefill_logits)"))?;
        // Scheduler allocation must precede every input upload.
        graph
            .prepare_outputs_for_upload(&[logits])
            .map_err(build("ggml_prepare_outputs(prefill_logits)"))?;
        inputs.compute(graph, logits, len, &self.tokens, &self.positions, mask)
    }
}

pub(crate) struct Inputs<'a> {
    pub(crate) token: GgmlCpuTensor<'a>,
    pub(crate) position: GgmlCpuTensor<'a>,
    pub(crate) row: GgmlCpuTensor<'a>,
    mask: GgmlCpuTensor<'a>,
}

impl<'a> Inputs<'a> {
    fn compute(
        self,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        logits: GgmlCpuTensor<'a>,
        len: usize,
        tokens: &[i32],
        positions: &[i32],
        mask: &[u16],
    ) -> Result<Vec<f32>, StepError> {
        graph
            .set_i32_slice(self.token, tokens, "batch_token")
            .map_err(build("ggml_set_i32_slice(batch_token)"))?;
        // Each sequence writes its own KV slice, so row IDs are local positions.
        graph
            .set_i32_slice(self.row, positions, "batch_row")
            .map_err(build("ggml_set_i32_slice(batch_row)"))?;
        graph
            .set_i32_slice(self.position, positions, "batch_position")
            .map_err(build("ggml_set_i32_slice(batch_position)"))?;
        graph
            .set_f16_bits_slice(self.mask, mask, "batch_self_mask")
            .map_err(build("ggml_set_f16_bits_slice(batch_mask)"))?;
        graph
            .compute_output_f32(logits, len)
            .map_err(|e| StepError::Execution(e.to_string()))
    }
}

pub(crate) fn submit<F: Seq2SeqServeBatchFamily>(
    registry: &ServeBatchEngineRegistry<F>,
    config: ServeBatchConfig,
    job: F::Job,
) -> Result<F::Output, F::Error>
where
    F::Job: Send,
    F::Output: Send,
    F::Error: Send,
{
    let config = config.validate_for_job::<F>(&job)?;
    let key = F::engine_key(&job, config.max_batch);
    let engine = registry.engine_for_key(key.clone(), config)?;
    let result = engine.submit(job);
    registry.evict_after_candidate_failure(&key, &engine);
    result
}

pub(crate) fn decode_error<F: Seq2SeqServeBatchFamily>(error: impl std::fmt::Display) -> F::Error {
    F::decode_failed(error.to_string())
}

pub(crate) struct BatchSlot<F: Seq2SeqServeBatchFamily> {
    pub(crate) job: F::Job,
    stop_token_ids: Vec<u32>,
    pub(crate) generated_tokens: Vec<u32>,
    pub(crate) generated_probabilities: Vec<f32>,
    pub(crate) stop_reason: Option<Seq2SeqGreedyDecodeStopReason>,
}

impl<F: Seq2SeqServeBatchFamily> BatchSlot<F> {
    pub(crate) fn new(job: F::Job) -> Result<Self, F::Error> {
        let config = F::decode_config(&job);
        let require = |what: &str| {
            F::decode_failed(format!(
                "{} serve batch requires {what}",
                F::THREAD_NAME_PREFIX
            ))
        };
        if config.initial_prompt_tokens.is_empty() {
            return Err(require("at least one prompt token"));
        }
        if config.vocab_size == 0 {
            return Err(require("vocab_size > 0"));
        }
        if config.max_generated_tokens == 0 {
            return Err(require("max_generated_tokens > 0"));
        }
        let stop_token_ids = build_seq2seq_greedy_stop_token_ids(config);
        Ok(Self {
            job,
            stop_token_ids,
            generated_tokens: Vec::new(),
            generated_probabilities: Vec::new(),
            stop_reason: None,
        })
    }

    pub(crate) fn is_done(&self) -> bool {
        self.stop_reason.is_some()
    }

    pub(crate) fn select_next_token_from_logits(
        &mut self,
        logits: Vec<f32>,
    ) -> Result<(), F::Error> {
        serve_batch_select_and_apply_greedy_step(
            F::decode_config(&self.job),
            &mut self.generated_tokens,
            &mut self.generated_probabilities,
            &mut self.stop_reason,
            &self.stop_token_ids,
            logits,
        )
        .map_err(decode_error::<F>)
    }

    pub(crate) fn decode_serial(
        cache: &mut Option<F::Runtime>,
        job: F::Job,
        step: impl Fn(&mut F::Runtime, &Self) -> Result<Vec<f32>, F::Error>,
    ) -> Result<Self, F::Error> {
        let runtime = match cache {
            Some(runtime) => runtime,
            None => cache.insert(F::Runtime::build_serial(&job)?),
        };
        runtime.configure_for_job(&job)?;
        runtime.populate_cross_attention_cache_serial(&job)?;
        let mut slot = Self::new(job)?;
        while !slot.is_done() {
            if slot.generated_tokens.len() >= F::decode_config(&slot.job).max_generated_tokens {
                slot.stop_reason = Some(Seq2SeqGreedyDecodeStopReason::BudgetExhausted);
                break;
            }
            if F::job_execution_context(&slot.job).control.is_canceled() {
                return Err(F::decode_failed(SERVE_BATCH_CANCEL_REASON.to_string()));
            }
            let logits = step(runtime, &slot)?;
            slot.select_next_token_from_logits(logits)?;
        }
        Ok(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_restarts_rows_for_each_sequence() {
        let Ok(batch) = Prefill::new("test", 2, 3, &[7, 4, 5]) else {
            panic!("valid prompt")
        };
        assert_eq!(batch.tokens, [7, 4, 5, 7, 4, 5]);
        assert_eq!(batch.positions, [0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn batch_limits_are_checked_before_execution() {
        let step =
            |pos, total| BatchStep::new("test", 2, 3, &[1, 2], &[0, pos], &[1, total]).is_ok();
        assert!(step(2, 3));
        assert!(!step(3, 3));
        assert!(!step(2, 4));
        assert!(!step(2, 0));
        assert!(matches!(
            output_len(usize::MAX, 2),
            Err(StepError::Overflow)
        ));
    }
}
