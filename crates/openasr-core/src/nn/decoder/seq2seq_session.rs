//! Width-one decode over a thread-affine backend. Only the backend owns KV.

use crate::ggml_runtime::GgmlSelectionEvidenceRef;
use crate::models::seq2seq_decoder_state::Seq2SeqDecoderState;
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeStepExecutor, Seq2SeqGreedyDecodeStepInput,
    Seq2SeqGreedyDecodeStepLogitsOutput,
};

pub(crate) trait Seq2SeqDecoder {
    type Audio: ?Sized;
    type Error: std::fmt::Display;

    /// Reset the self-attention history and project the encoder output once.
    fn prepare(
        &mut self,
        audio: &Self::Audio,
        state: Seq2SeqDecoderState,
    ) -> Result<(), Self::Error>;

    /// Append the prompt or one token, returning logits for the final position.
    fn append(
        &mut self,
        tokens: &[u32],
        past: usize,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Self::Error>;

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef>;
}

pub(crate) struct Seq2SeqDecodeSession<'a, D>(&'a mut D);

impl<'a, D: Seq2SeqDecoder> Seq2SeqDecodeSession<'a, D> {
    pub(crate) fn start(
        decoder: &'a mut D,
        audio: &D::Audio,
        state: Seq2SeqDecoderState,
    ) -> Result<Self, D::Error> {
        decoder.prepare(audio, state)?;
        Ok(Self(decoder))
    }
}

impl<D: Seq2SeqDecoder> Seq2SeqGreedyDecodeStepExecutor for Seq2SeqDecodeSession<'_, D> {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let (tokens, past) = match input.generated_tokens.split_last() {
            None => (input.initial_prompt_tokens, 0),
            Some((last, prior)) => (
                std::slice::from_ref(last),
                input.initial_prompt_tokens.len() + prior.len(),
            ),
        };
        self.0
            .append(tokens, past)
            .map_err(|error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: error.to_string(),
            })
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.0.take_compute_evidence()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::seq2seq_decoder_state::Seq2SeqStateAxis;

    #[derive(Default)]
    struct Backend {
        prepares: usize,
        appends: Vec<(Vec<u32>, usize)>,
    }

    impl Seq2SeqDecoder for Backend {
        type Audio = ();
        type Error = std::convert::Infallible;

        fn prepare(&mut self, _: &(), _: Seq2SeqDecoderState) -> Result<(), Self::Error> {
            self.prepares += 1;
            Ok(())
        }

        fn append(
            &mut self,
            tokens: &[u32],
            past: usize,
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
        let axis = Seq2SeqStateAxis {
            logical_positions: 4,
            resident_positions: 4,
            hard_position_cap: 4,
        };
        let state = Seq2SeqDecoderState {
            self_attention: axis,
            cross_attention: axis,
        };
        let mut backend = Backend::default();
        for prompt in [&[10, 11][..], &[20]] {
            let mut session = Seq2SeqDecodeSession::start(&mut backend, &(), state).unwrap();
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
