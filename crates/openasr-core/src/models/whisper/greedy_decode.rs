use crate::PhraseBiasConfig;
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, BuiltinSeq2SeqDecodePolicyTokenSource,
    run_builtin_seq2seq_decode_policy,
};
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeStepExecutor,
};

pub(crate) fn run_whisper_greedy_decode_loop(
    config: &BuiltinSeq2SeqDecodePolicyConfigInput,
    token_source: &dyn BuiltinSeq2SeqDecodePolicyTokenSource,
    phrase_bias: Option<&PhraseBiasConfig>,
    step_executor: &mut dyn Seq2SeqGreedyDecodeStepExecutor,
    decode_text_token_ids: &dyn Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
    control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
) -> Result<Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeError> {
    run_builtin_seq2seq_decode_policy(
        crate::WHISPER_DECODE_POLICY_ID,
        config,
        token_source,
        phrase_bias,
        step_executor,
        decode_text_token_ids,
        control,
        decode_work_progress,
        unstable_decode_text,
    )
}

pub(super) fn greedy_decode_message(error: &Seq2SeqGreedyDecodeError) -> String {
    error.display_for("whisper").to_string()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::models::seq2seq_greedy_decode::{
        Seq2SeqGreedyDecodeStepInput, Seq2SeqGreedyDecodeStepLogitsOutput,
        Seq2SeqGreedyDecodeStopReason,
    };

    struct SyntheticStepExecutor {
        vocab_size: usize,
        sequence: Vec<u32>,
        logits_calls: usize,
    }

    impl Seq2SeqGreedyDecodeStepExecutor for SyntheticStepExecutor {
        fn decode_step_logits(
            &mut self,
            input: Seq2SeqGreedyDecodeStepInput<'_>,
        ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
            self.logits_calls = self.logits_calls.saturating_add(1);
            let token_id = self
                .sequence
                .get(input.step_index)
                .copied()
                .ok_or_else(|| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!("missing synthetic token for step {}", input.step_index),
                })?;
            let token_idx = usize::try_from(token_id).map_err(|_| {
                Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!("synthetic token {token_id} cannot fit usize"),
                }
            })?;
            if token_idx >= self.vocab_size {
                return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!("synthetic token {token_id} out of vocab"),
                });
            }
            let mut logits = vec![-1000.0_f32; self.vocab_size];
            logits[token_idx] = 1000.0;
            Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                logits,
                greedy_token_hint: None,
            })
        }
    }

    struct SyntheticTokenSource {
        token_ids_by_content: BTreeMap<&'static str, u32>,
    }

    impl BuiltinSeq2SeqDecodePolicyTokenSource for SyntheticTokenSource {
        fn start_of_transcript_token_id(&self) -> Option<u32> {
            Some(10)
        }

        fn transcribe_token_id(&self) -> Option<u32> {
            Some(11)
        }

        fn no_timestamps_token_id(&self) -> Option<u32> {
            Some(12)
        }

        fn token_id_by_content(&self, content: &str) -> Option<u32> {
            self.token_ids_by_content.get(content).copied()
        }
    }

    impl crate::models::phrase_bias_decode::PhraseBiasTokenEncoder for SyntheticTokenSource {
        fn encode_phrase_bias_tokens(&self, _phrase: &str) -> Result<Option<Vec<u32>>, String> {
            Ok(None)
        }
    }

    #[test]
    fn tokenizer_error_keeps_the_family_label_and_original_reason() {
        let error = Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
            reason: "seq2seq token 17".to_owned(),
        };
        assert_eq!(
            greedy_decode_message(&error),
            "whisper greedy decode tokenizer decode failed: seq2seq token 17"
        );
    }

    #[test]
    fn greedy_decode_turns_token_sequence_into_text() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2, 7],
            logits_calls: 0,
        };
        let token_table = BTreeMap::from([(1, "he"), (2, "llo")]);
        let decode_text_token_ids = |token_ids: &[u32]| {
            let mut out = String::new();
            for token_id in token_ids {
                let Some(piece) = token_table.get(token_id) else {
                    return Err(Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                        reason: format!("token {token_id} missing from synthetic decoder table"),
                    });
                };
                out.push_str(piece);
            }
            Ok(out)
        };
        let config = BuiltinSeq2SeqDecodePolicyConfigInput {
            initial_prompt_tokens: vec![42, 43],
            eot_token_id: 7,
            vocab_size: 16,
            max_generated_tokens: 8,
        };

        let output = run_whisper_greedy_decode_loop(
            &config,
            &SyntheticTokenSource {
                token_ids_by_content: BTreeMap::new(),
            },
            None,
            &mut step_executor,
            &decode_text_token_ids,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1, 2]);
        assert_eq!(output.text, "hello");
        assert_eq!(step_executor.logits_calls, 3);
    }

    #[test]
    fn greedy_decode_fails_closed_when_eot_is_missing() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 8,
            sequence: vec![1, 2, 3],
            logits_calls: 0,
        };
        let token_table = BTreeMap::from([(1, "a"), (2, "b"), (3, "c")]);
        let decode_text_token_ids = |token_ids: &[u32]| {
            let mut out = String::new();
            for token_id in token_ids {
                let Some(piece) = token_table.get(token_id) else {
                    return Err(Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                        reason: format!("token {token_id} missing from synthetic decoder table"),
                    });
                };
                out.push_str(piece);
            }
            Ok(out)
        };
        let config = BuiltinSeq2SeqDecodePolicyConfigInput {
            initial_prompt_tokens: vec![99],
            eot_token_id: 7,
            vocab_size: 8,
            max_generated_tokens: 3,
        };

        let error = run_whisper_greedy_decode_loop(
            &config,
            &SyntheticTokenSource {
                token_ids_by_content: BTreeMap::new(),
            },
            None,
            &mut step_executor,
            &decode_text_token_ids,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect_err("no EOT should fail closed");

        // Regression: this error must carry the actually-generated partial
        // prefix, not silently drop it. Before this fix,
        // `map_shared_error` discarded the shared driver's
        // `generated_tokens`/`generated_probabilities` with a `..` pattern
        // (the field didn't even exist on `Seq2SeqGreedyDecodeError` yet),
        // so a caller had no partial output to degrade to and had to
        // hard-fail the whole transcription on any max-tokens-cap runaway
        // (e.g. an OOD decode with no `--language` hint). The executor layer
        // (`ggml_executor::run_whisper_decode_loop`) now degrades this exact
        // case to the generated prefix instead of erroring the call, mirroring
        // cohere/moonshine/qwen -- this test pins that the data survives the
        // round trip so that degrade path has something to degrade to.
        match error {
            Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
                max_generated_tokens,
                generated_tokens,
                generated_probabilities,
            } => {
                assert_eq!(max_generated_tokens, 3);
                assert_eq!(generated_tokens, vec![1, 2, 3]);
                assert_eq!(generated_probabilities.len(), generated_tokens.len());
            }
            other => panic!("expected EotNotReachedBeforeMaxTokens, got {other:?}"),
        }
    }

    /// The family wrapper must carry the driver's stop reason out, both when
    /// the model finished on its own and when the degenerate-repeat guard cut
    /// the decode short. Dropping it here is what leaves the executor unable to
    /// tell a complete transcript from a truncated one -- a difference the
    /// caller never sees, because both come back as a successful decode with
    /// less text.
    #[test]
    fn whisper_wrapper_carries_the_driver_stop_reason() {
        use crate::models::seq2seq_greedy_decode::default_max_consecutive_ngram_repeats;

        let token_table = BTreeMap::from([(1, "a"), (5, "gu")]);
        let decode_text_token_ids = |token_ids: &[u32]| {
            let mut out = String::new();
            for token_id in token_ids {
                let Some(piece) = token_table.get(token_id) else {
                    return Err(Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                        reason: format!("token {token_id} missing from synthetic decoder table"),
                    });
                };
                out.push_str(piece);
            }
            Ok(out)
        };

        // Normal completion: the model emits its own stop token.
        let mut complete_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 7],
            logits_calls: 0,
        };
        let complete = run_whisper_greedy_decode_loop(
            &BuiltinSeq2SeqDecodePolicyConfigInput {
                initial_prompt_tokens: vec![42],
                eot_token_id: 7,
                vocab_size: 16,
                max_generated_tokens: 8,
            },
            &(),
            None,
            &mut complete_executor,
            &decode_text_token_ids,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("stop-token decode succeeds");
        assert_eq!(
            complete.stop_reason,
            Seq2SeqGreedyDecodeStopReason::StopToken
        );
        assert!(
            !complete.stop_reason.is_truncated(),
            "a stop-token decode must not be reported as truncated"
        );

        // Degenerate loop: the guard ends the decode, and that must NOT be
        // laundered into a stop token.
        let stutter_len = default_max_consecutive_ngram_repeats(1);
        let mut looping_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![5; stutter_len],
            logits_calls: 0,
        };
        let looped = run_whisper_greedy_decode_loop(
            &BuiltinSeq2SeqDecodePolicyConfigInput {
                initial_prompt_tokens: vec![42],
                eot_token_id: 7,
                vocab_size: 16,
                max_generated_tokens: stutter_len,
            },
            &(),
            None,
            &mut looping_executor,
            &decode_text_token_ids,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("guard-stopped decode still returns the kept prefix");
        assert_eq!(
            looped.stop_reason,
            Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard
        );
        assert!(looped.stop_reason.is_truncated());
        assert_eq!(looped.generated_tokens, vec![5]);
    }
}
