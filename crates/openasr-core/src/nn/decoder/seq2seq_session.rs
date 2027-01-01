//! Width-one decode over a thread-affine backend. Only the backend owns KV.

use crate::ggml_runtime::GgmlSelectionEvidenceRef;
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeStepExecutor, Seq2SeqGreedyDecodeStepInput,
    Seq2SeqGreedyDecodeStepLogitsOutput,
};

pub(crate) trait Seq2SeqDecoder {
    type Error: std::fmt::Display;

    /// Append the prompt or one token, returning logits for the final position.
    fn append(
        &mut self,
        tokens: &[u32],
        past: usize,
        step_index: usize,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Self::Error>;

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef>;
}

pub(crate) struct Seq2SeqDecodeSession<'a, D>(&'a mut D);

impl<'a, D: Seq2SeqDecoder> Seq2SeqDecodeSession<'a, D> {
    /// Project the encoder output and initialize a new backend sequence.
    pub(crate) fn start(
        decoder: &'a mut D,
        prepare: impl FnOnce(&mut D) -> Result<(), D::Error>,
    ) -> Result<Self, D::Error> {
        prepare(decoder)?;
        Ok(Self::prepared(decoder))
    }

    /// Adopt a sequence whose cross attention was already prepared for a
    /// family-specific probe. Generation still starts with a complete prompt.
    pub(crate) fn prepared(decoder: &'a mut D) -> Self {
        Self(decoder)
    }
}

impl<D: Seq2SeqDecoder> Seq2SeqGreedyDecodeStepExecutor for Seq2SeqDecodeSession<'_, D> {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let (tokens, past) = step_tokens(&input);
        self.0
            .append(tokens, past, input.step_index)
            .map_err(|error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: error.to_string(),
            })
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.0.take_compute_evidence()
    }
}

fn step_tokens<'a>(input: &Seq2SeqGreedyDecodeStepInput<'a>) -> (&'a [u32], usize) {
    match input.generated_tokens.split_last() {
        None => (input.initial_prompt_tokens, 0),
        Some((last, prior)) => (
            std::slice::from_ref(last),
            input.initial_prompt_tokens.len() + prior.len(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Backend {
        prepares: usize,
        appends: Vec<(Vec<u32>, usize)>,
    }

    impl Seq2SeqDecoder for Backend {
        type Error = std::convert::Infallible;

        fn append(
            &mut self,
            tokens: &[u32],
            past: usize,
            _step_index: usize,
        ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Self::Error> {
            self.appends.push((tokens.to_vec(), past));
            Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(1),
            })
        }

        fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
            None
        }
    }

    #[test]
    fn prepares_once_and_appends_only_the_new_token_after_prefill() {
        let mut backend = Backend::default();
        for prompt in [&[10, 11][..], &[20]] {
            let mut session = Seq2SeqDecodeSession::start(&mut backend, |decoder| {
                decoder.prepares += 1;
                Ok(())
            })
            .unwrap();
            for (step_index, generated_tokens) in
                [&[][..], &[30], &[30, 31]].into_iter().enumerate()
            {
                session
                    .decode_step_logits(Seq2SeqGreedyDecodeStepInput {
                        initial_prompt_tokens: prompt,
                        generated_tokens,
                        step_index,
                    })
                    .unwrap();
            }
        }
        assert_eq!(backend.prepares, 2);
        assert_eq!(
            backend.appends,
            [
                (vec![10, 11], 0),
                (vec![30], 2),
                (vec![31], 3),
                (vec![20], 0),
                (vec![30], 1),
                (vec![31], 2),
            ]
        );
    }
}
