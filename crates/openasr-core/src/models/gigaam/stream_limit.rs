//! Request-envelope bound for one upstream ready-batch graph.
use crate::capacity::topology::InvocationEnvelope;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamLimitError {
    InvalidChunk,
    InvalidEnvelope,
    Overflow,
}

/// Carries the caller's existing invocation bound, rounded up for the
/// frontend and final chunk padding. Actual graph buffers remain subject to
/// the shared ggml memory broker; this is not a memory-admission lease.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamBatchLimit {
    chunk: usize,
    max_feature_frames: usize,
    max_samples: usize,
}
impl StreamBatchLimit {
    pub(crate) fn from_invocation(
        chunk: usize,
        envelope: InvocationEnvelope,
    ) -> Result<Self, StreamLimitError> {
        if !matches!(chunk, 4 | 8 | 16) {
            return Err(StreamLimitError::InvalidChunk);
        }
        if envelope.sample_rate_hz().get() != 16_000 || envelope.max_sequences().get() != 1 {
            return Err(StreamLimitError::InvalidEnvelope);
        }
        let block = chunk.checked_mul(4).ok_or(StreamLimitError::Overflow)?;
        let frames = envelope
            .max_samples()
            .checked_add(159)
            .ok_or(StreamLimitError::Overflow)?
            / 160;
        let blocks = frames
            .checked_add(block - 1)
            .ok_or(StreamLimitError::Overflow)?
            / block;
        let max_feature_frames = blocks
            .checked_mul(block)
            .ok_or(StreamLimitError::Overflow)?;
        Ok(Self {
            chunk,
            max_feature_frames,
            max_samples: envelope.max_samples(),
        })
    }
    pub(super) fn max_samples(self) -> usize {
        self.max_samples
    }
    pub(crate) fn chunk(self) -> usize {
        self.chunk
    }
    pub(crate) fn feature_frames(self) -> usize {
        self.max_feature_frames
    }
    pub(crate) fn encoder_frames(self) -> usize {
        self.max_feature_frames / 4
    }
}

#[cfg(test)]
pub(super) fn test_limit(chunk: usize, max_encoder_frames: usize) -> StreamBatchLimit {
    let samples = max_encoder_frames.checked_mul(4 * 160).unwrap();
    StreamBatchLimit::from_invocation(
        chunk,
        InvocationEnvelope::new(std::num::NonZeroU32::new(16000).unwrap(), samples).unwrap(),
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;
    #[test]
    fn envelope_bound_is_checked_and_rounded_up_without_truncation() {
        let e = InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), 32001).unwrap();
        assert_eq!(
            StreamBatchLimit::from_invocation(4, e)
                .unwrap()
                .max_samples(),
            32001
        );
        assert_eq!(
            StreamBatchLimit::from_invocation(4, e)
                .unwrap()
                .feature_frames(),
            208
        );
        assert_eq!(
            StreamBatchLimit::from_invocation(8, e)
                .unwrap()
                .feature_frames(),
            224
        );
        assert!(StreamBatchLimit::from_invocation(3, e).is_err());
        let wrong = InvocationEnvelope::new(NonZeroU32::new(8000).unwrap(), 16000).unwrap();
        assert!(StreamBatchLimit::from_invocation(4, wrong).is_err());
        let huge = InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), usize::MAX).unwrap();
        assert!(StreamBatchLimit::from_invocation(4, huge).is_err());
    }
}
