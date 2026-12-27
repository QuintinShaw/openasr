//! Admission for decoder history. During growth both allocations are live:
//! the previous lease stays attached until the new one is reconciled.
use crate::models::ctc_greedy_decode::{CtcTokenFrameSpan, IncrementalCtcGreedyDecoder};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryOwner,
};

#[derive(Default)]
pub(super) struct RnntHistory {
    pub tokens: Vec<u32>,
    pub frames: Vec<usize>,
}

pub(super) trait History: Sized {
    type Position;
    fn capacities(&self) -> (usize, usize);
    fn copy_with_capacity(&self, capacity: usize) -> Result<Self, String>;
}

impl History for IncrementalCtcGreedyDecoder {
    type Position = CtcTokenFrameSpan;
    fn capacities(&self) -> (usize, usize) {
        self.run_capacities()
    }
    fn copy_with_capacity(&self, capacity: usize) -> Result<Self, String> {
        self.try_copy_with_run_capacity(capacity)
    }
}

impl History for RnntHistory {
    type Position = usize;
    fn capacities(&self) -> (usize, usize) {
        (self.tokens.capacity(), self.frames.capacity())
    }
    fn copy_with_capacity(&self, capacity: usize) -> Result<Self, String> {
        let mut next = Self::default();
        next.tokens
            .try_reserve_exact(capacity)
            .map_err(|e| e.to_string())?;
        next.frames
            .try_reserve_exact(capacity)
            .map_err(|e| e.to_string())?;
        next.tokens.extend_from_slice(&self.tokens);
        next.frames.extend_from_slice(&self.frames);
        Ok(next)
    }
}

fn bytes<P>((ids, positions): (usize, usize)) -> Result<u64, String> {
    ids.checked_mul(size_of::<u32>())
        .and_then(|n| n.checked_add(positions.checked_mul(size_of::<P>())?))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| "GigaAM history size overflow".into())
}

pub(super) fn reserve<H: History>(
    history: &mut SystemMemoryOwner<H>,
    needed: usize,
) -> Result<(), String> {
    let (ids, positions) = history.capacities();
    if needed <= ids.min(positions) {
        return Ok(());
    }
    let target = needed
        .max(16)
        .checked_next_power_of_two()
        .ok_or("GigaAM history capacity overflow")?;
    let requested = bytes::<H::Position>((target, target))?;
    let quote = SystemMemoryAllocationQuote::new("gigaam.decode.history", requested, requested)
        .map_err(|e| e.to_string())?;
    *history = SystemMemoryOwner::try_allocate(quote, || {
        let next = history.copy_with_capacity(target)?;
        let actual = bytes::<H::Position>(next.capacities())?;
        Ok(SystemMemoryAllocationOutcome::new(next, actual, actual))
    })
    .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broker_refuses_growth_before_mutation_and_releases_both_histories() {
        use super::super::decode::{CtcHead, RnntHead, RnntSelectionError};
        use crate::device::execution_memory::{
            DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
        };
        use crate::device::execution_policy::DefaultExecutionPolicyResolver;
        use crate::models::native_execution_services::{
            NativeExecutionServices, install_native_execution_services,
        };
        use std::sync::Arc;
        for minimum_headroom_bytes in [u64::MAX, 0] {
            let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
                maximum_owned_basis_points: 10_000,
                minimum_headroom_bytes,
            }));
            let root = NativeExecutionServices::new_with_broker(
                Arc::new(DefaultExecutionPolicyResolver),
                broker.clone(),
            )
            .unwrap();
            let _guard = install_native_execution_services(&root);
            let used = || broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes;
            let mut ctc = CtcHead::new(2, 3, ()).unwrap();
            let mut rnnt = RnntHead::new(2, ());
            rnnt.prediction = Some(((), 17));
            let row = [1., 0., 0.];
            if minimum_headroom_bytes != 0 {
                assert!(ctc.append_frame(&row).is_err());
                assert_eq!(ctc.emissions().open, None);
                assert!(matches!(
                    rnnt.select(&row),
                    Err(RnntSelectionError::Admission(_))
                ));
                assert_eq!(rnnt.prediction, Some(((), 17)));
                assert!(rnnt.emissions().closed.is_empty());
                assert_eq!(used(), 0);
            } else {
                ctc.append_frame(&row).unwrap();
                rnnt.select(&row).unwrap();
                let before = used();
                assert!(before > 0);
                ctc.reserve_frames(32).unwrap();
                rnnt.reserve_frames(32).unwrap();
                assert!(used() > before);
                assert_eq!(ctc.emissions().open, Some(0));
                assert_eq!(rnnt.emissions().closed, &[0]);
                ctc.append_frame(&[0., 0., 1.]).unwrap();
                assert_eq!(ctc.emissions().closed, &[0]);
            }
            drop((ctc, rnnt));
            assert_eq!(used(), 0);
        }
    }

    #[test]
    fn history_growth_keeps_previous_data_on_overflow() {
        let mut h = SystemMemoryOwner::without_allocation(RnntHistory::default());
        reserve(&mut h, 1).unwrap();
        h.tokens.push(7);
        h.frames.push(4);
        reserve(&mut h, 17).unwrap();
        let before = h.capacities();
        assert!(reserve(&mut h, usize::MAX).is_err());
        assert_eq!(h.capacities(), before);
        assert_eq!(h.tokens, [7]);
        assert_eq!(h.frames, [4]);
    }
}
