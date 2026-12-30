use super::*;

use crate::models::device_greedy_token::device_top1_token_id;

fn validate_top1_token_id(
    token_id: i32,
    vocab_size: usize,
) -> Result<u32, Qwen3AsrLlmLogitsHeadError> {
    if token_id < 0 || token_id as usize >= vocab_size {
        return Err(Qwen3AsrLlmLogitsHeadError::InvalidTop1Token {
            token_id,
            vocab_size,
        });
    }
    Ok(token_id as u32)
}

impl Qwen3AsrLlmLogitsHead {
    pub(crate) fn mapped_output_weight_payload(&self) -> Option<&GgufOwnedWeightTensorPayload> {
        match &self.ggml_output_weight.as_ref()?.payload {
            LogitsWeightPayload::Mapped(payload) => Some(payload),
            LogitsWeightPayload::TestBytes(_) => None,
        }
    }

    pub(crate) fn compute_top1_token_for_last_hidden(
        &self,
        hidden: &[f32],
    ) -> Result<u32, Qwen3AsrLlmLogitsHeadError> {
        if hidden.len() != self.d_model {
            return Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenStateShape {
                got: hidden.len(),
                expected: self.d_model,
            });
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
        }

        let logits = self.compute_logits_for_last_hidden(hidden)?;
        let mut best_index = 0usize;
        let mut best_value = f32::NEG_INFINITY;
        for (index, value) in logits.iter().copied().enumerate() {
            if value > best_value {
                best_value = value;
                best_index = index;
            }
        }
        u32::try_from(best_index).map_err(|_| Qwen3AsrLlmLogitsHeadError::AllocationOverflow)
    }
}

impl Qwen3AsrLlmLogitsHeadRuntime {
    pub(crate) fn reused_logits_row_count_for_test(&self) -> Option<usize> {
        self.executor
            .as_ref()
            .and_then(|executor| executor.reuse.as_ref().map(|reuse| reuse.row_count))
    }

    pub(crate) fn reused_logits_prepared_node_count_for_test(&self) -> Option<usize> {
        self.executor.as_ref().and_then(|executor| {
            executor
                .reuse
                .as_ref()
                .and_then(|reuse| reuse.session.prepared_native_node_count_for_test())
        })
    }

    pub(crate) fn compute_top1_token_for_last_hidden(
        &mut self,
        head: &Qwen3AsrLlmLogitsHead,
        hidden: &[f32],
    ) -> Result<u32, Qwen3AsrLlmLogitsHeadError> {
        self.validate_head(head)?;
        if let Some(executor) = self.executor.as_mut() {
            if hidden.len() != head.d_model {
                return Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenStateShape {
                    got: hidden.len(),
                    expected: head.d_model,
                });
            }
            if hidden.iter().any(|value| !value.is_finite()) {
                return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
            }
            let token_id = executor.compute_top1(hidden).map_err(|source| {
                Qwen3AsrLlmLogitsHeadError::GgmlGraphFailed {
                    reason: source.to_string(),
                }
            })?;
            return validate_top1_token_id(token_id, head.vocab_size);
        }
        head.compute_top1_token_for_last_hidden(hidden)
    }

    pub(crate) fn compute_top1_tokens_for_hidden_rows(
        &mut self,
        head: &Qwen3AsrLlmLogitsHead,
        hidden: &[f32],
        row_count: usize,
    ) -> Result<Vec<u32>, Qwen3AsrLlmLogitsHeadError> {
        self.validate_head(head)?;
        let expected_hidden = head
            .d_model
            .checked_mul(row_count)
            .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
        if row_count == 0 || hidden.len() != expected_hidden {
            return Err(Qwen3AsrLlmLogitsHeadError::InvalidHiddenRowsShape {
                got: hidden.len(),
                row_count,
                hidden_size: head.d_model,
            });
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3AsrLlmLogitsHeadError::NonFiniteInputs);
        }
        if let Some(executor) = self.executor.as_mut() {
            let token_ids = executor
                .compute_top1_rows(hidden, row_count)
                .map_err(|source| Qwen3AsrLlmLogitsHeadError::GgmlGraphFailed {
                    reason: source.to_string(),
                })?;
            return token_ids
                .into_iter()
                .map(|token_id| validate_top1_token_id(token_id, head.vocab_size))
                .collect();
        }
        let logits = head.compute_logits_for_hidden_rows(hidden, row_count)?;
        let expected = head
            .vocab_size
            .checked_mul(row_count)
            .ok_or(Qwen3AsrLlmLogitsHeadError::AllocationOverflow)?;
        if logits.len() != expected {
            return Err(Qwen3AsrLlmLogitsHeadError::InvalidLogitsRowsShape {
                got: logits.len(),
                row_count,
                vocab_size: head.vocab_size,
            });
        }
        logits
            .chunks_exact(head.vocab_size)
            .map(|row| {
                let mut best_index = 0usize;
                let mut best_value = f32::NEG_INFINITY;
                for (index, value) in row.iter().copied().enumerate() {
                    if value > best_value {
                        best_index = index;
                        best_value = value;
                    }
                }
                u32::try_from(best_index)
                    .map_err(|_| Qwen3AsrLlmLogitsHeadError::AllocationOverflow)
            })
            .collect()
    }
}

impl Qwen3AsrLlmLogitsHeadGraphExecutor {
    fn compute_top1(&mut self, hidden: &[f32]) -> Result<i32, GgmlCpuGraphError> {
        if hidden.len() != self.d_model {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "logits head hidden width mismatch",
            });
        }
        // Deliberately per-call. A prepared standalone logits-head top-1 graph
        // can alias stale i32 output storage on GPU-class non-scheduler backends
        // and has segfaulted under scheduler-backed decode. The hot greedy path is fused
        // into the resident whole-decoder graph instead; keep this shared Qwen
        // helper as a simple fallback with no hidden persistent crash path.
        self.compute_top1_rows(hidden, 1)?.into_iter().next().ok_or(
            GgmlCpuGraphError::OutputByteSizeMismatch {
                expected: std::mem::size_of::<i32>(),
                actual: 0,
            },
        )
    }

    fn compute_top1_rows(
        &mut self,
        hidden: &[f32],
        row_count: usize,
    ) -> Result<Vec<i32>, GgmlCpuGraphError> {
        let expected_hidden =
            self.d_model
                .checked_mul(row_count)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "logits head top-1 hidden rows shape overflow",
                })?;
        if row_count == 0 || hidden.len() != expected_hidden {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "logits head top-1 hidden rows shape mismatch",
            });
        }
        let mut graph = self.runner.start_graph();
        let hidden_tensor =
            graph.new_tensor_2d_f32(self.d_model, row_count, "qwen_llm_logits_top1_hidden_rows")?;
        graph.set_input(hidden_tensor)?;
        let normed = graph.rms_norm(hidden_tensor, self.rms_norm_epsilon)?;
        let normed = graph.mul(normed, self.arena.graph_tensor(self.output_norm_weight))?;
        let logits = graph.mul_mat(self.output_weight.as_graph_tensor(&self.arena), normed)?;
        let top1 = graph.top1_argmax_first_max(logits)?;
        graph.set_output(top1)?;
        graph.prepare_outputs_for_upload(&[top1])?;
        graph.set_f32_slice(hidden_tensor, hidden, "qwen_llm_logits_top1_hidden_rows")?;
        graph
            .compute_output_i32(top1, row_count)?
            .into_iter()
            .map(|token_id| {
                device_top1_token_id(token_id, self.vocab_size).and_then(|id| {
                    i32::try_from(id).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                        reason: "device top-1 token id does not fit i32",
                    })
                })
            })
            .collect()
    }
}
