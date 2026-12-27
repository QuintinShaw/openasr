//! Host-only streaming masks, admitted separately from native GGML buffers.
use super::attention_stream::ChunkGeometry;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryCapacity, SystemMemoryOwner,
};

pub(super) struct StreamMaskSet {
    pub(super) attention: Vec<f32>,
    pub(super) context: Vec<f32>,
    pub(super) future: [Vec<f32>; 2],
}

pub(super) struct StreamMasks {
    pub(super) stacks: [StreamMaskSet; 3],
}

/// Counts only host Vec payloads. GGML graph/context and device allocations
/// are independently reserved by the shared native backend admission path.
fn quote_mask_bytes(geometry: &[ChunkGeometry; 3]) -> Result<u64, String> {
    let mut elements = 0_usize;
    for g in geometry {
        let (frames, history) = g.dimensions().map_err(|e| e.to_string())?;
        let n = frames
            .checked_mul(history)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| frames.checked_mul(2).and_then(|f| n.checked_add(f)))
            .ok_or("GigaAM mask element count overflow")?;
        elements = elements
            .checked_add(n)
            .ok_or("GigaAM mask count overflow")?;
    }
    let bytes = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or("GigaAM mask byte count overflow")?;
    u64::try_from(bytes).map_err(|_| "GigaAM mask size exceeds u64".into())
}

fn build_masks(geometry: [ChunkGeometry; 3]) -> Result<StreamMasks, String> {
    #[cfg(test)]
    MASK_BUILDS.with(|n| n.set(n.get() + 1));
    fn stack(g: ChunkGeometry) -> Result<StreamMaskSet, String> {
        Ok(StreamMaskSet {
            attention: g.additive_mask().map_err(|e| e.to_string())?,
            context: g.binary_context().map_err(|e| e.to_string())?,
            future: [
                g.future_mask(1).map_err(|e| e.to_string())?,
                g.future_mask(2).map_err(|e| e.to_string())?,
            ],
        })
    }
    Ok(StreamMasks {
        stacks: [
            stack(geometry[0])?,
            stack(geometry[1])?,
            stack(geometry[2])?,
        ],
    })
}

pub(super) fn admit_stream_masks(
    geometry: [ChunkGeometry; 3],
) -> Result<SystemMemoryOwner<StreamMasks>, String> {
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM mask construction canceled".into());
    }
    let bytes = quote_mask_bytes(&geometry)?;
    let quote = SystemMemoryAllocationQuote::new("gigaam.stream.host-masks", bytes, bytes)
        .map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate_transaction(quote, || {
        let masks = build_masks(geometry)?;
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM mask construction canceled".into());
        }
        let mut actual = SystemMemoryCapacity::default();
        for stack in &masks.stacks {
            actual.add_vec(&stack.attention, "attention mask")?;
            actual.add_vec(&stack.context, "convolution mask")?;
            for future in &stack.future {
                actual.add_vec(future, "future mask")?;
            }
        }
        let bytes = actual.finish();
        Ok::<_, String>(SystemMemoryAllocationOutcome::new(masks, bytes, bytes))
    })
    .map_err(|error| match error {
        SystemMemoryAllocationTransactionError::Allocation(reason) => reason,
        SystemMemoryAllocationTransactionError::Capacity(error) => error.to_string(),
    })
}

#[cfg(test)]
thread_local! { static MASK_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::topology::InvocationEnvelope;
    use crate::device::execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
    };
    use crate::device::execution_policy::DefaultExecutionPolicyResolver;
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    use std::{num::NonZeroU32, sync::Arc};

    fn geometries(batch: usize, position: usize) -> [ChunkGeometry; 3] {
        let envelope =
            InvocationEnvelope::new(NonZeroU32::new(16000).unwrap(), batch * 4 * 160).unwrap();
        let limit =
            super::super::stream_limit::StreamBatchLimit::from_invocation(4, envelope).unwrap();
        std::array::from_fn(|i| {
            let downsample = if i == 1 { 2 } else { 1 };
            ChunkGeometry {
                position,
                chunk: 4,
                batch,
                limit,
                downsample,
                past: (position / downsample).min(32 / downsample),
                valid: batch / downsample,
            }
        })
    }
    fn services(headroom: u64) -> (NativeExecutionServices, Arc<DeviceMemoryBrokerSet>) {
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
    }
    #[test]
    fn checked_quote_matches_actual_mask_capacities_and_fails_invalid_geometry() {
        for batch in [4, 8, 64] {
            let geometry = geometries(batch, 32);
            let expected = quote_mask_bytes(&geometry).unwrap();
            let masks = build_masks(geometry).unwrap();
            let actual: usize = masks
                .stacks
                .iter()
                .map(|s| {
                    s.attention.capacity()
                        + s.context.capacity()
                        + s.future[0].capacity()
                        + s.future[1].capacity()
                })
                .sum();
            assert_eq!(expected, (actual * 4) as u64);
        }
        assert_eq!(
            quote_mask_bytes(&geometries(9968, 32)).unwrap(),
            1_794_439_360
        );
        let mut bad = geometries(4, 0);
        bad[0].position = usize::MAX;
        assert!(quote_mask_bytes(&bad).is_err());
    }
    #[test]
    fn cancellation_before_mask_admission_never_builds() {
        use std::sync::atomic::AtomicBool;
        let (root, broker) = services(0);
        let _scope = install_native_execution_services(&root);
        let cancel = Arc::new(AtomicBool::new(true));
        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&cancel);
        MASK_BUILDS.with(|n| n.set(0));
        assert!(admit_stream_masks(geometries(4, 0)).is_err());
        MASK_BUILDS.with(|n| assert_eq!(n.get(), 0));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }
    #[test]
    fn broker_rejects_before_allocation_and_releases_after_drop() {
        let (root, broker) = services(u64::MAX);
        let guard = install_native_execution_services(&root);
        MASK_BUILDS.with(|n| n.set(0));
        assert!(admit_stream_masks(geometries(4, 0)).is_err());
        MASK_BUILDS.with(|n| assert_eq!(n.get(), 0));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
        drop(guard);
        let (root, broker) = services(0);
        let _guard = install_native_execution_services(&root);
        let masks = admit_stream_masks(geometries(4, 0)).unwrap();
        assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes > 0);
        drop(masks);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }
}
