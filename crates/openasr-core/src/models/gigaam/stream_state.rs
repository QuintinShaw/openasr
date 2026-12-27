//! Request-local bounded caches for the single-sequence chunk graph.
use super::stream_limit::StreamBatchLimit;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryCapacity, SystemMemoryOwner,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamStateError {
    InvalidChunk,
    InvalidTransition,
    LimitExceeded,
    InvalidCache,
    NonFinite,
    Overflow,
    Allocation,
    AdmissionUnavailable,
    Canceled,
}

#[derive(Default)]
pub(crate) struct LayerHostCache {
    pub query: Option<Vec<f32>>,
    pub value: Option<Vec<f32>>,
    pub mean: Option<Vec<f32>>,
    pub convolution: Option<Vec<f32>>,
}

pub(crate) struct NextStreamCaches {
    pub frontend: [Vec<f32>; 4],
    pub layers: Vec<LayerHostCache>,
}

/// Cache tensors are F32 activation history only, never model weights. A
/// caller computes a full graph into a candidate and then commits atomically.
pub(crate) struct StreamState {
    chunk: usize,
    max_ready_frames: usize,
    position: usize,
    finished: bool,
    frontend: [Vec<f32>; 4],
    layers: Vec<LayerHostCache>,
}
fn zeros(size: usize) -> Result<Vec<f32>, StreamStateError> {
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .map_err(|_| StreamStateError::Allocation)?;
    out.resize(size, 0.);
    Ok(out)
}
fn spec(index: usize) -> (usize, usize, bool) {
    if index < 4 {
        (768, 1, true)
    } else if index < 15 {
        (1024, 2, false)
    } else {
        (768, 1, true)
    }
}
fn finite(values: &[f32]) -> bool {
    values.iter().all(|x| x.is_finite())
}

// At most 32 outer-stack frames and 16 middle-stack frames are retained.
// This reservation excludes graph outputs while they are still candidates;
// those must have their own invocation lease before construction.
fn max_cache_bytes() -> Result<u64, StreamStateError> {
    let outer = 768_usize
        .checked_mul(3 * 32 + 2)
        .and_then(|n| n.checked_mul(8))
        .ok_or(StreamStateError::Overflow)?;
    let middle = 1024_usize
        .checked_mul(2 * 16)
        .and_then(|n| n.checked_mul(11))
        .ok_or(StreamStateError::Overflow)?;
    let elements = 4064_usize
        .checked_add(outer)
        .and_then(|n| n.checked_add(middle))
        .ok_or(StreamStateError::Overflow)?;
    let bytes = elements
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|n| {
            19_usize
                .checked_mul(std::mem::size_of::<LayerHostCache>())
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(StreamStateError::Overflow)?;
    u64::try_from(bytes).map_err(|_| StreamStateError::Overflow)
}

fn cache_capacity(
    frontend: &[Vec<f32>; 4],
    layers: &Vec<LayerHostCache>,
) -> Result<u64, StreamStateError> {
    let mut capacity = SystemMemoryCapacity::default();
    capacity
        .add_vec(layers, "GigaAM layer cache descriptors")
        .map_err(|_| StreamStateError::Overflow)?;
    for v in frontend {
        capacity
            .add_vec(v, "GigaAM frontend cache")
            .map_err(|_| StreamStateError::Overflow)?;
    }
    for layer in layers {
        for v in [&layer.query, &layer.value, &layer.mean, &layer.convolution]
            .into_iter()
            .flatten()
        {
            capacity
                .add_vec(v, "GigaAM layer cache")
                .map_err(|_| StreamStateError::Overflow)?;
        }
    }
    Ok(capacity.finish())
}

impl StreamState {
    pub(crate) fn new(
        limit: StreamBatchLimit,
    ) -> Result<SystemMemoryOwner<Self>, StreamStateError> {
        let max = max_cache_bytes()?;
        let quote = SystemMemoryAllocationQuote::new("gigaam.stream.state", max, max)
            .map_err(|_| StreamStateError::AdmissionUnavailable)?;
        SystemMemoryOwner::try_allocate_transaction(quote, || {
            let state = Self::new_inner(limit)?;
            let actual = cache_capacity(&state.frontend, &state.layers)?;
            Ok(SystemMemoryAllocationOutcome::new(state, actual, actual))
        })
        .map_err(|e| match e {
            SystemMemoryAllocationTransactionError::Allocation(e) => e,
            SystemMemoryAllocationTransactionError::Capacity(_) => {
                StreamStateError::AdmissionUnavailable
            }
        })
    }

    #[cfg(test)]
    pub(super) fn new_for_test(limit: StreamBatchLimit) -> Result<Self, StreamStateError> {
        Self::new_inner(limit)
    }

    fn new_inner(limit: StreamBatchLimit) -> Result<Self, StreamStateError> {
        #[cfg(test)]
        STATE_BUILDS.with(|count| count.set(count.get() + 1));
        let chunk = limit.chunk();
        let max_ready_frames = limit.feature_frames();
        if !matches!(chunk, 4 | 8 | 16) || max_ready_frames < chunk * 4 {
            return Err(StreamStateError::InvalidChunk);
        }
        let frontend = [
            zeros(128)?,
            zeros(64 * 16)?,
            zeros(31 * 32)?,
            zeros(2 * 15 * 64)?,
        ];
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(19)
            .map_err(|_| StreamStateError::Allocation)?;
        for index in 0..19 {
            let (dim, _, has_conv) = spec(index);
            layers.push(LayerHostCache {
                convolution: if has_conv {
                    Some(zeros(dim * 2)?)
                } else {
                    None
                },
                ..LayerHostCache::default()
            });
        }
        Ok(Self {
            chunk,
            max_ready_frames,
            position: 0,
            finished: false,
            frontend,
            layers,
        })
    }
    pub(crate) fn chunk(&self) -> usize {
        self.chunk
    }
    pub(crate) fn position(&self) -> usize {
        self.position
    }
    pub(crate) fn frontend(&self) -> &[Vec<f32>; 4] {
        &self.frontend
    }
    pub(crate) fn layers(&self) -> &[LayerHostCache] {
        &self.layers
    }
    pub(crate) fn finished(&self) -> bool {
        self.finished
    }

    /// Close after an empty final flush when the last full block was already
    /// committed. No graph or padded feature block is fabricated.
    pub(crate) fn finish_empty(&mut self) -> Result<(), StreamStateError> {
        if self.finished {
            return Err(StreamStateError::InvalidTransition);
        }
        self.finished = true;
        Ok(())
    }

    /// `valid_input` is the number of non-padding log-mel frames in this
    /// batch. Partial batches are terminal. An empty flush is handled by the
    /// packetizer without constructing a graph.
    pub(crate) fn commit(
        &mut self,
        batch_input: usize,
        valid_input: usize,
        final_block: bool,
        next: NextStreamCaches,
    ) -> Result<(), StreamStateError> {
        let full = self
            .chunk
            .checked_mul(4)
            .ok_or(StreamStateError::Overflow)?;
        if batch_input > self.max_ready_frames {
            return Err(StreamStateError::LimitExceeded);
        }
        if self.finished
            || !self.position.is_multiple_of(self.chunk)
            || batch_input == 0
            || !batch_input.is_multiple_of(full)
            || valid_input == 0
            || valid_input > batch_input
            || (batch_input - valid_input) >= full
            || (valid_input != batch_input && !final_block)
        {
            return Err(StreamStateError::InvalidTransition);
        }
        let valid_output = valid_input.div_ceil(4);
        let next_position = self
            .position
            .checked_add(valid_output)
            .ok_or(StreamStateError::Overflow)?;
        if next.layers.len() != 19 {
            return Err(StreamStateError::InvalidCache);
        }
        for (values, expected) in next
            .frontend
            .iter()
            .zip([128, 64 * 16, 31 * 32, 2 * 15 * 64])
        {
            if values.len() != expected {
                return Err(StreamStateError::InvalidCache);
            }
            if !finite(values) {
                return Err(StreamStateError::NonFinite);
            }
        }
        for (index, layer) in next.layers.iter().enumerate() {
            #[cfg(test)]
            if let Some(cancel) = CANCEL_DURING_VALIDATION.take() {
                cancel.store(true, std::sync::atomic::Ordering::Release);
            }
            let (dim, ds, has_conv) = spec(index);
            let past = (self.position / ds).min(32 / ds);
            let count = past
                .checked_add(batch_input / 4 / ds)
                .ok_or(StreamStateError::Overflow)?
                .min(32 / ds);
            let elements = dim.checked_mul(count).ok_or(StreamStateError::Overflow)?;
            let (Some(q), Some(v)) = (&layer.query, &layer.value) else {
                return Err(StreamStateError::InvalidCache);
            };
            if q.len() != elements || v.len() != elements {
                return Err(StreamStateError::InvalidCache);
            }
            if !finite(q) || !finite(v) {
                return Err(StreamStateError::NonFinite);
            }
            match (&layer.mean, &layer.convolution, has_conv) {
                (Some(mean), Some(conv), true)
                    if mean.len() == elements && conv.len() == dim * 2 =>
                {
                    if !finite(mean) || !finite(conv) {
                        return Err(StreamStateError::NonFinite);
                    }
                }
                (None, None, false) => {}
                _ => return Err(StreamStateError::InvalidCache),
            }
        }
        if cache_capacity(&next.frontend, &next.layers)? > max_cache_bytes()? {
            return Err(StreamStateError::LimitExceeded);
        }
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err(StreamStateError::Canceled);
        }
        self.frontend = next.frontend;
        self.layers = next.layers;
        self.position = next_position;
        self.finished = final_block;
        Ok(())
    }
}

#[cfg(test)]
thread_local! { static STATE_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
thread_local! {
    static CANCEL_DURING_VALIDATION: std::cell::Cell<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::topology::InvocationEnvelope;
    use std::num::NonZeroU32;
    fn limit(chunk: usize, frames: usize) -> StreamBatchLimit {
        StreamBatchLimit::from_invocation(
            chunk,
            InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), frames * 160).unwrap(),
        )
        .unwrap()
    }
    fn candidate(state: &StreamState, value: f32) -> NextStreamCaches {
        candidate_batch(state, state.chunk * 4, value)
    }
    fn candidate_batch(state: &StreamState, batch_input: usize, value: f32) -> NextStreamCaches {
        let frontend = state.frontend.each_ref().map(|v| vec![value; v.len()]);
        let layers = (0..19)
            .map(|i| {
                let (dim, ds, has_conv) = spec(i);
                let n =
                    ((state.position / ds).min(32 / ds) + batch_input / 4 / ds).min(32 / ds) * dim;
                LayerHostCache {
                    query: Some(vec![value; n]),
                    value: Some(vec![value; n]),
                    mean: has_conv.then(|| vec![value; n]),
                    convolution: has_conv.then(|| vec![value; dim * 2]),
                }
            })
            .collect();
        NextStreamCaches { frontend, layers }
    }
    #[test]
    fn session_lease_fails_under_budget_and_releases_on_drop() {
        use crate::device::execution_memory::{
            DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
        };
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        use crate::models::native_execution_services::{
            NativeExecutionServices, install_native_execution_services,
        };
        use std::sync::Arc;
        let make = |headroom| {
            let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
                maximum_owned_basis_points: 10_000,
                minimum_headroom_bytes: headroom,
            }));
            let root = NativeExecutionServices::new_with_broker(
                Arc::new(DefaultExecutionPolicyResolver),
                broker.clone(),
            )
            .unwrap();
            (root, broker)
        };
        let (root, broker) = make(u64::MAX);
        let guard = install_native_execution_services(&root);
        STATE_BUILDS.with(|count| count.set(0));
        assert!(matches!(
            StreamState::new(limit(4, 64)),
            Err(StreamStateError::AdmissionUnavailable)
        ));
        STATE_BUILDS.with(|count| assert_eq!(count.get(), 0));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
        drop(guard);
        let (root, broker) = make(0);
        let _guard = install_native_execution_services(&root);
        let state = StreamState::new(limit(4, 64)).unwrap();
        assert!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes
                >= max_cache_bytes().unwrap()
        );
        drop(state);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }
    #[test]
    fn full_history_fits_reserved_state_bound() {
        let mut state = StreamState::new_inner(limit(4, 64)).unwrap();
        state.position = 32;
        let next = candidate(&state, 1.);
        assert!(
            cache_capacity(&next.frontend, &next.layers).unwrap() <= max_cache_bytes().unwrap()
        );
        state.commit(16, 16, false, next).unwrap();
        assert_eq!(state.position(), 36);
    }
    #[test]
    fn cancellation_during_validation_preserves_committed_state() {
        let mut state = StreamState::new_inner(limit(4, 64)).unwrap();
        let first = candidate(&state, 1.);
        state.commit(16, 16, false, first).unwrap();
        let next = candidate(&state, 2.);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&cancel);
        CANCEL_DURING_VALIDATION.set(Some(cancel));
        assert_eq!(
            state.commit(16, 16, true, next),
            Err(StreamStateError::Canceled)
        );
        assert_eq!(state.position(), 4);
        assert!(!state.finished());
        assert!(state.frontend.iter().flatten().all(|&v| v == 1.));
        for layer in &state.layers {
            for values in [&layer.query, &layer.value, &layer.mean, &layer.convolution]
                .into_iter()
                .flatten()
            {
                assert!(values.iter().all(|&v| v == 1.));
            }
        }
    }
    #[test]
    fn rejects_excess_cache_capacity_without_advancing() {
        let mut state = StreamState::new_inner(limit(4, 64)).unwrap();
        let mut next = candidate(&state, 1.);
        next.frontend[0]
            .try_reserve_exact(max_cache_bytes().unwrap() as usize)
            .unwrap();
        assert_eq!(
            state.commit(16, 16, false, next),
            Err(StreamStateError::LimitExceeded)
        );
        assert_eq!(state.position(), 0);
        assert!(!state.finished());
    }
    #[test]
    fn packetizer_and_state_handle_empty_and_partial_final_flush() {
        use super::super::stream_packet::FeaturePacketizer;
        let cap = limit(4, 64);
        let mut state = StreamState::new_inner(cap).unwrap();
        let mut packets = FeaturePacketizer::new_for_test::<StreamStateError>(cap).unwrap();
        packets
            .push(&vec![0.; 16 * 64], false, |block, valid, final_batch| {
                let next = candidate_batch(&state, block.len() / 64, 1.);
                state.commit(block.len() / 64, valid, final_batch, next)
            })
            .unwrap();
        packets
            .push(&[], true, |_, _, _| -> Result<(), StreamStateError> {
                panic!("empty flush must not create a batch")
            })
            .unwrap();
        state.finish_empty().unwrap();
        assert_eq!(state.position(), 4);
        assert!(state.finished());
        let mut state = StreamState::new_inner(cap).unwrap();
        let mut packets = FeaturePacketizer::new_for_test::<StreamStateError>(cap).unwrap();
        packets
            .push(
                &vec![0.; 3 * 64],
                false,
                |_, _, _| -> Result<(), StreamStateError> { panic!("incomplete packet must wait") },
            )
            .unwrap();
        packets
            .push(&[], true, |block, valid, final_batch| {
                let next = candidate_batch(&state, block.len() / 64, 1.);
                state.commit(block.len() / 64, valid, final_batch, next)
            })
            .unwrap();
        assert_eq!(state.position(), 1);
        assert!(state.finished());
    }
    #[test]
    fn multi_chunk_commit_uses_full_batch_and_enforces_request_limit() {
        let mut state = StreamState::new_inner(limit(4, 64)).unwrap();
        let next = candidate_batch(&state, 48, 1.);
        state.commit(48, 48, false, next).unwrap();
        assert_eq!(state.position(), 12);
        assert_eq!(state.layers()[0].query.as_ref().unwrap().len(), 12 * 768);
        let next = candidate_batch(&state, 32, 2.);
        state.commit(32, 21, true, next).unwrap();
        assert_eq!(state.position(), 18);
        assert_eq!(state.layers()[0].query.as_ref().unwrap().len(), 20 * 768);
        assert!(state.finished());
        let mut state = StreamState::new_inner(limit(4, 32)).unwrap();
        let next = candidate_batch(&state, 48, 0.);
        assert_eq!(
            state.commit(48, 48, false, next),
            Err(StreamStateError::LimitExceeded)
        );
        assert_eq!(state.position(), 0);
    }
    #[test]
    fn state_is_bounded_and_commits_only_whole_valid_candidates() {
        for chunk in [4, 8, 16] {
            let mut state = StreamState::new_inner(limit(chunk, chunk * 64)).unwrap();
            for _ in 0..12 {
                let next = candidate(&state, 1.);
                state.commit(chunk * 4, chunk * 4, false, next).unwrap();
                assert!(
                    state
                        .layers()
                        .iter()
                        .enumerate()
                        .all(|(i, c)| c.query.as_ref().unwrap().len()
                            <= spec(i).0 * (32 / spec(i).1))
                );
            }
            let position = state.position();
            let mut bad = candidate(&state, 2.);
            bad.layers[1].query.as_mut().unwrap().pop();
            assert_eq!(
                state.commit(chunk * 4, chunk * 4, false, bad),
                Err(StreamStateError::InvalidCache)
            );
            assert_eq!(state.position(), position);
            assert_eq!(state.frontend()[0][0], 1.);
            let mut bad = candidate(&state, 2.);
            bad.frontend[0][0] = f32::NAN;
            assert_eq!(
                state.commit(chunk * 4, chunk * 4, false, bad),
                Err(StreamStateError::NonFinite)
            );
            assert_eq!(state.position(), position);
            let next = candidate(&state, 3.);
            assert_eq!(
                state.commit(chunk * 4, 1, false, next),
                Err(StreamStateError::InvalidTransition)
            );
            let next = candidate(&state, 3.);
            state.commit(chunk * 4, 1, true, next).unwrap();
            assert_eq!(state.position(), position + 1);
            assert!(state.finished());
            let next = candidate(&state, 4.);
            assert_eq!(
                state.commit(chunk * 4, chunk * 4, false, next),
                Err(StreamStateError::InvalidTransition)
            );
        }
        let mut overflowing = StreamState::new_inner(limit(4, 64)).unwrap();
        overflowing.position = usize::MAX - (usize::MAX % 4);
        let next = candidate(&overflowing, 0.);
        assert_eq!(
            overflowing.commit(16, 16, false, next),
            Err(StreamStateError::Overflow)
        );
        let mut empty = StreamState::new_inner(limit(4, 64)).unwrap();
        empty.finish_empty().unwrap();
        assert!(empty.finished());
        assert_eq!(
            empty.finish_empty(),
            Err(StreamStateError::InvalidTransition)
        );
    }
}
