//! Bounded per-call ready batching for the upstream 4x frontend cadence.
use super::stream_limit::StreamBatchLimit;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryOwner,
};
const MEL_BINS: usize = 64;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PacketError<E> {
    InvalidChunk,
    InvalidPacket,
    LimitExceeded,
    Finished,
    Poisoned,
    Allocation,
    AdmissionUnavailable,
    Process(E),
}

/// At most one incomplete chunk persists between calls. All ready chunks in
/// one upstream call are emitted together, preserving F16 RoPE semantics.
/// The caller must derive `max_ready_frames` from its request/memory admission
/// limit. A call exceeding it fails before mutation; it is never split.
pub(crate) struct FeaturePacketizer {
    block_values: usize,
    max_ready_values: usize,
    pending: Vec<f32>,
    finished: bool,
    poisoned: bool,
}
impl FeaturePacketizer {
    pub(crate) fn new<E>(
        limit: StreamBatchLimit,
    ) -> Result<SystemMemoryOwner<Self>, PacketError<E>> {
        let bytes = limit
            .chunk()
            .checked_mul(4)
            .and_then(|n| n.checked_mul(MEL_BINS))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(PacketError::InvalidChunk)?;
        let bytes = u64::try_from(bytes).map_err(|_| PacketError::InvalidChunk)?;
        let quote = SystemMemoryAllocationQuote::new("gigaam.stream.packetizer", bytes, bytes)
            .map_err(|_| PacketError::AdmissionUnavailable)?;
        SystemMemoryOwner::try_allocate_transaction(quote, || {
            let state = Self::new_inner(limit)?;
            let actual = state
                .pending
                .capacity()
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|n| u64::try_from(n).ok())
                .ok_or(PacketError::InvalidChunk)?;
            Ok(SystemMemoryAllocationOutcome::new(state, actual, actual))
        })
        .map_err(|e| match e {
            SystemMemoryAllocationTransactionError::Allocation(e) => e,
            SystemMemoryAllocationTransactionError::Capacity(_) => {
                PacketError::AdmissionUnavailable
            }
        })
    }
    #[cfg(test)]
    pub(super) fn new_for_test<E>(limit: StreamBatchLimit) -> Result<Self, PacketError<E>> {
        Self::new_inner(limit)
    }
    fn new_inner<E>(limit: StreamBatchLimit) -> Result<Self, PacketError<E>> {
        let encoder_chunk = limit.chunk();
        let max_ready_frames = limit.feature_frames();
        if !matches!(encoder_chunk, 4 | 8 | 16) {
            return Err(PacketError::InvalidChunk);
        }
        let block_values = encoder_chunk
            .checked_mul(4)
            .and_then(|x| x.checked_mul(MEL_BINS))
            .ok_or(PacketError::InvalidChunk)?;
        let max_ready_values = max_ready_frames
            .checked_mul(MEL_BINS)
            .ok_or(PacketError::InvalidChunk)?;
        if max_ready_values < block_values {
            return Err(PacketError::InvalidChunk);
        }
        let mut pending = Vec::new();
        pending
            .try_reserve_exact(block_values)
            .map_err(|_| PacketError::Allocation)?;
        Ok(Self {
            block_values,
            max_ready_values,
            pending,
            finished: false,
            poisoned: false,
        })
    }
    /// Emits at most one batch per call, padded only on final. Callback failure
    /// poisons the packetizer because the caller's graph may have side effects.
    pub(crate) fn push<E>(
        &mut self,
        packet: &[f32],
        final_packet: bool,
        mut process: impl FnMut(&[f32], usize, bool) -> Result<(), E>,
    ) -> Result<(), PacketError<E>> {
        if self.poisoned {
            return Err(PacketError::Poisoned);
        }
        if self.finished {
            return Err(PacketError::Finished);
        }
        if !packet.len().is_multiple_of(MEL_BINS) {
            return Err(PacketError::InvalidPacket);
        }
        let total = self
            .pending
            .len()
            .checked_add(packet.len())
            .ok_or(PacketError::LimitExceeded)?;
        let ready = if final_packet {
            total
        } else {
            total / self.block_values * self.block_values
        };
        let padded = ready
            .checked_add(self.block_values - 1)
            .ok_or(PacketError::LimitExceeded)?
            / self.block_values
            * self.block_values;
        // The upstream RoPE table has 10,000 rows; do not allocate a
        // batch whose encoder span already exceeds that structural limit.
        if padded > self.max_ready_values || padded / MEL_BINS / 4 > 10_000 {
            return Err(PacketError::LimitExceeded);
        }
        if ready > 0 {
            let bytes = padded
                .checked_mul(std::mem::size_of::<f32>())
                .and_then(|n| u64::try_from(n).ok())
                .ok_or(PacketError::LimitExceeded)?;
            let quote =
                SystemMemoryAllocationQuote::new("gigaam.stream.packet-batch", bytes, bytes)
                    .map_err(|_| PacketError::AdmissionUnavailable)?;
            let from_packet = ready - self.pending.len();
            let batch = SystemMemoryOwner::try_allocate_transaction(quote, || {
                #[cfg(test)]
                BATCH_BUILDS.with(|count| count.set(count.get() + 1));
                let mut batch = Vec::new();
                batch
                    .try_reserve_exact(padded)
                    .map_err(|_| PacketError::Allocation)?;
                batch.extend_from_slice(&self.pending);
                batch.extend_from_slice(&packet[..from_packet]);
                batch.resize(padded, 0.);
                let actual = batch
                    .capacity()
                    .checked_mul(std::mem::size_of::<f32>())
                    .and_then(|n| u64::try_from(n).ok())
                    .ok_or(PacketError::LimitExceeded)?;
                Ok(SystemMemoryAllocationOutcome::new(batch, actual, actual))
            })
            .map_err(|e| match e {
                SystemMemoryAllocationTransactionError::Allocation(e) => e,
                SystemMemoryAllocationTransactionError::Capacity(_) => {
                    PacketError::AdmissionUnavailable
                }
            })?;
            if let Err(error) = process(&batch, ready / MEL_BINS, final_packet) {
                self.poisoned = true;
                return Err(PacketError::Process(error));
            }
            self.pending.clear();
            self.pending.extend_from_slice(&packet[from_packet..]);
        } else {
            self.pending.extend_from_slice(packet);
        }
        if final_packet {
            self.finished = true;
        }
        Ok(())
    }
}

#[cfg(test)]
thread_local! { static BATCH_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::topology::InvocationEnvelope;
    use std::num::NonZeroU32;
    #[test]
    fn packetizer_broker_rejects_without_mutation_and_releases() {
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
        let mut packetizer = FeaturePacketizer::new_for_test::<()>(limit(4, 32)).unwrap();
        packetizer
            .push(&vec![1.; 3 * MEL_BINS], false, |_, _, _| Ok::<(), ()>(()))
            .unwrap();
        let before = packetizer.pending.clone();
        let input = vec![2.; 13 * MEL_BINS];
        let (root, broker) = make(u64::MAX);
        let guard = install_native_execution_services(&root);
        assert!(matches!(
            FeaturePacketizer::new::<()>(limit(4, 32)),
            Err(PacketError::AdmissionUnavailable)
        ));
        let mut called = false;
        BATCH_BUILDS.with(|count| count.set(0));
        assert_eq!(
            packetizer.push(&input, false, |_, _, _| {
                called = true;
                Ok::<(), ()>(())
            }),
            Err(PacketError::AdmissionUnavailable)
        );
        assert!(!called);
        BATCH_BUILDS.with(|count| assert_eq!(count.get(), 0));
        assert_eq!(packetizer.pending, before);
        assert!(!packetizer.poisoned && !packetizer.finished);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
        drop(guard);
        let (root, broker) = make(0);
        let _guard = install_native_execution_services(&root);
        let packetizer = FeaturePacketizer::new::<()>(limit(4, 32)).unwrap();
        assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes > 0);
        drop(packetizer);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }
    fn limit(chunk: usize, frames: usize) -> StreamBatchLimit {
        StreamBatchLimit::from_invocation(
            chunk,
            InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), frames * 160).unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn per_call_ready_batches_preserve_boundaries_and_final_padding() {
        for chunk in [4, 8, 16] {
            let block = chunk * 4;
            let data: Vec<_> = (0..(block * 4 + 3) * MEL_BINS).map(|i| i as f32).collect();
            let mut p = FeaturePacketizer::new_for_test::<()>(limit(chunk, block * 8)).unwrap();
            let mut out = Vec::new();
            let mut collect = |x: &[f32], valid, final_block| {
                out.push((x.to_vec(), valid, final_block));
                Ok::<(), ()>(())
            };
            p.push(&data[..3 * MEL_BINS], false, &mut collect).unwrap();
            p.push(
                &data[3 * MEL_BINS..(block * 3 + 1) * MEL_BINS],
                false,
                &mut collect,
            )
            .unwrap();
            p.push(&data[(block * 3 + 1) * MEL_BINS..], true, &mut collect)
                .unwrap();
            assert_eq!(out.len(), 2);
            assert_eq!(out[0].1, block * 3);
            assert!(!out[0].2);
            assert_eq!(out[1].1, block + 3);
            assert!(out[1].2);
            assert_eq!(&out[0].0[..], &data[..block * 3 * MEL_BINS]);
            assert_eq!(
                &out[1].0[..(block + 3) * MEL_BINS],
                &data[block * 3 * MEL_BINS..]
            );
            assert!(out[1].0[(block + 3) * MEL_BINS..].iter().all(|&x| x == 0.));
        }
    }
    #[test]
    fn limit_errors_leave_pending_unchanged_and_callback_failure_poisoned() {
        let mut p = FeaturePacketizer::new_for_test::<()>(limit(4, 32)).unwrap();
        let mut calls = 0;
        p.push(&vec![1.; 3 * MEL_BINS], false, |_, _, _| {
            calls += 1;
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(
            p.push(&vec![1.; 46 * MEL_BINS], false, |_, _, _| {
                calls += 1;
                Ok::<(), ()>(())
            }),
            Err(PacketError::LimitExceeded)
        );
        assert_eq!(p.pending.len(), 3 * MEL_BINS);
        assert_eq!(calls, 0);
        p.push(&vec![1.; 13 * MEL_BINS], false, |_, n, _| {
            calls += 1;
            assert_eq!(n, 16);
            Ok::<(), ()>(())
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(
            p.push(&[1.], false, |_, _, _| Ok::<(), ()>(())),
            Err(PacketError::InvalidPacket)
        );
        p.push(&[], true, |_, _, _| Ok::<(), ()>(())).unwrap();
        assert_eq!(
            p.push(&[], false, |_, _, _| Ok::<(), ()>(())),
            Err(PacketError::Finished)
        );
        let mut p = FeaturePacketizer::new_for_test::<&str>(limit(4, 16)).unwrap();
        assert_eq!(
            p.push(&vec![0.; 16 * MEL_BINS], false, |_, _, _| Err("fail")),
            Err(PacketError::Process("fail"))
        );
        assert_eq!(
            p.push(&[], true, |_, _, _| Ok::<(), &str>(())),
            Err(PacketError::Poisoned)
        );
    }
}
