/// Validated logical and resident position spans for one Qwen-shaped causal
/// decoder invocation.
///
/// The two numbers are intentionally carried as one typed value so a caller
/// cannot accidentally size fresh KV to the session reserve, or size a
/// reusable device graph to the current chunk. `logical_positions` is the
/// exact physical greedy-write span for this invocation: `P + G - 1` for a
/// non-empty generation budget, because the final sampled token is returned
/// rather than fed back into the decoder. The semantic `P + G` context limit is
/// validated separately. `resident_positions` is the stable physical-write
/// envelope shared by every legal chunk in the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct LlmKvCacheCapacity {
    logical_positions: usize,
    resident_positions: usize,
}

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub(crate) enum LlmKvCacheCapacityError {
    #[error("causal decoder request carries no planned persistent state")]
    DecoderStateNotPlanned,
    #[error("causal decoder state axis '{state}' is invalid: {source}")]
    InvalidStateAxis {
        state: &'static str,
        #[source]
        source: crate::capacity::topology::TopologyError,
    },
    #[error("causal decoder logical KV span must be positive")]
    ZeroLogicalPositions,
    #[error(
        "causal decoder resident KV span {resident_positions} does not cover logical span {logical_positions}"
    )]
    ResidentDoesNotCoverLogical {
        logical_positions: usize,
        resident_positions: usize,
    },
    #[error(
        "causal decoder runtime measured {measured_positions} KV positions, but the planner proved {planned_positions}"
    )]
    LogicalPositionMismatch {
        planned_positions: usize,
        measured_positions: usize,
    },
}

impl LlmKvCacheCapacity {
    pub(crate) fn from_decoder_state(
        state: &crate::models::ggml_asr_executor::GgmlAsrDecoderState,
        state_id: &'static str,
    ) -> Result<Self, LlmKvCacheCapacityError> {
        let crate::models::ggml_asr_executor::GgmlAsrDecoderState::Planned(plan) = state else {
            return Err(LlmKvCacheCapacityError::DecoderStateNotPlanned);
        };
        let axis = plan
            .position_axis(
                state_id,
                crate::capacity::topology::StateKind::SelfAttentionKv,
            )
            .map_err(|source| LlmKvCacheCapacityError::InvalidStateAxis {
                state: state_id,
                source,
            })?;
        Self::new(axis.logical_positions, axis.resident_positions)
    }

    pub(crate) fn new(
        logical_positions: usize,
        resident_positions: usize,
    ) -> Result<Self, LlmKvCacheCapacityError> {
        if logical_positions == 0 {
            return Err(LlmKvCacheCapacityError::ZeroLogicalPositions);
        }
        if resident_positions < logical_positions {
            return Err(LlmKvCacheCapacityError::ResidentDoesNotCoverLogical {
                logical_positions,
                resident_positions,
            });
        }
        Ok(Self {
            logical_positions,
            resident_positions,
        })
    }

    pub(crate) const fn logical_positions(self) -> usize {
        self.logical_positions
    }

    pub(crate) const fn resident_positions(self) -> usize {
        self.resident_positions
    }

    /// Cross-check the planner against the real prompt and generation budget
    /// materialized by the executor. The planner is never allowed to silently
    /// replace runtime semantics, and the runtime is never allowed to fall
    /// back to a historical constant when the two drift.
    pub(crate) fn validate_measured_logical_positions(
        self,
        measured_positions: usize,
    ) -> Result<Self, LlmKvCacheCapacityError> {
        if measured_positions != self.logical_positions {
            return Err(LlmKvCacheCapacityError::LogicalPositionMismatch {
                planned_positions: self.logical_positions,
                measured_positions,
            });
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests;
