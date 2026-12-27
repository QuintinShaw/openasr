//! Caller-owned host readback storage for GigaAM graphs.
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryCapacity, SystemMemoryOwner,
};

/// The native graph buffer remains separately admitted by GGML. This lease
/// covers only the f32 host output, and must follow it beyond graph teardown.
pub(super) fn admit_graph_readback(elements: usize) -> Result<SystemMemoryOwner<Vec<f32>>, String> {
    if elements == 0 {
        return Err("empty GigaAM graph readback".into());
    }
    let bytes = elements
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|v| u64::try_from(v).ok())
        .ok_or("GigaAM graph readback size overflow")?;
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM readback canceled".into());
    }
    let quote = SystemMemoryAllocationQuote::new("gigaam.graph.readback", bytes, bytes)
        .map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate_transaction(quote, || {
        #[cfg(test)]
        READBACK_BUILDS.with(|count| count.set(count.get() + 1));
        let mut output = Vec::new();
        output
            .try_reserve_exact(elements)
            .map_err(|_| "GigaAM readback allocation failed")?;
        output.resize(elements, 0.);
        let actual = output
            .capacity()
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|v| u64::try_from(v).ok())
            .ok_or("GigaAM graph readback capacity overflow")?;
        Ok::<_, String>(SystemMemoryAllocationOutcome::new(output, actual, actual))
    })
    .map_err(|e| match e {
        SystemMemoryAllocationTransactionError::Allocation(e) => e,
        SystemMemoryAllocationTransactionError::Capacity(e) => e.to_string(),
    })
}

/// The group owner retains the lease while cache readbacks are transferred to
/// an independently admitted session. Callers must not drop it before commit.
pub(super) fn admit_graph_cache_readbacks(
    lengths: &[usize],
) -> Result<SystemMemoryOwner<Vec<Vec<f32>>>, String> {
    if lengths.is_empty() || lengths.contains(&0) {
        return Err("empty GigaAM cache readback".into());
    }
    let bytes = lengths
        .iter()
        .try_fold(0_usize, |sum, &len| {
            len.checked_mul(std::mem::size_of::<f32>())
                .and_then(|n| sum.checked_add(n))
        })
        .and_then(|n| {
            lengths
                .len()
                .checked_mul(std::mem::size_of::<Vec<f32>>())
                .and_then(|metadata| n.checked_add(metadata))
        })
        .and_then(|n| u64::try_from(n).ok())
        .ok_or("GigaAM cache readback size overflow")?;
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM readback canceled".into());
    }
    let quote = SystemMemoryAllocationQuote::new("gigaam.graph.cache-readbacks", bytes, bytes)
        .map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate_transaction(quote, || {
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(lengths.len())
            .map_err(|_| "GigaAM cache descriptor allocation failed")?;
        for &len in lengths {
            if crate::ggml_runtime::thread_job_cancel_requested() {
                return Err("GigaAM cache readback canceled".into());
            }
            let mut buffer = Vec::new();
            buffer
                .try_reserve_exact(len)
                .map_err(|_| "GigaAM cache readback allocation failed")?;
            buffer.resize(len, 0.);
            buffers.push(buffer);
        }
        let mut capacity = SystemMemoryCapacity::default();
        capacity.add_vec(&buffers, "GigaAM cache readback descriptors")?;
        for buffer in &buffers {
            capacity.add_vec(buffer, "GigaAM cache readback")?;
        }
        let actual = capacity.finish();
        Ok::<_, String>(SystemMemoryAllocationOutcome::new(buffers, actual, actual))
    })
    .map_err(|e| match e {
        SystemMemoryAllocationTransactionError::Allocation(e) => e,
        SystemMemoryAllocationTransactionError::Capacity(e) => e.to_string(),
    })
}

#[cfg(test)]
thread_local! { static READBACK_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryPolicy, MemoryDomainKey,
    };
    use crate::device::execution_policy::DefaultExecutionPolicyResolver;
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    use std::sync::Arc;
    fn services(headroom: u64) -> (NativeExecutionServices, Arc<DeviceMemoryBrokerSet>) {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: headroom,
        }));
        (
            NativeExecutionServices::new_with_broker(
                Arc::new(DefaultExecutionPolicyResolver),
                broker.clone(),
            )
            .unwrap(),
            broker,
        )
    }
    #[test]
    fn admitted_readback_runs_actual_ggml_forward_and_survives_graph() {
        use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlCpuGraphRunner};
        let (root, broker) = services(0);
        let _guard = install_native_execution_services(&root);
        let mut result = admit_graph_readback(4).unwrap();
        {
            let mut runner =
                GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).unwrap();
            let mut graph = runner.start_graph();
            let input = graph.new_tensor_1d_f32(4, "test input").unwrap();
            graph.set_input(input).unwrap();
            let output = graph.relu(input).unwrap();
            graph.set_output(output).unwrap();
            graph
                .set_f32_slice(input, &[-2., -1., 1., 3.], "test input")
                .unwrap();
            graph
                .compute_outputs_into_f32(&mut [(output, result.as_mut_slice())])
                .unwrap();
        }
        assert_eq!(result.as_slice(), &[0., 0., 1., 3.]);
        assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes >= 16);
        drop(result);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }

    #[test]
    fn readback_rejects_overflow_and_budget_before_allocation_and_refunds() {
        let (root, broker) = services(u64::MAX);
        let guard = install_native_execution_services(&root);
        READBACK_BUILDS.with(|n| n.set(0));
        assert!(admit_graph_readback(usize::MAX).is_err());
        assert!(admit_graph_cache_readbacks(&[usize::MAX, 1]).is_err());
        assert!(admit_graph_readback(32).is_err());
        assert!(admit_graph_cache_readbacks(&[32, 16]).is_err());
        READBACK_BUILDS.with(|n| assert_eq!(n.get(), 0));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
        drop(guard);
        let (root, broker) = services(0);
        let _guard = install_native_execution_services(&root);
        let mut output = admit_graph_readback(32).unwrap();
        output[0] = 1.;
        assert_eq!(output[0], 1.);
        assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes >= 128);
        drop(output);
        let caches = admit_graph_cache_readbacks(&[32, 16]).unwrap();
        assert_eq!(caches[0].len(), 32);
        assert_eq!(caches[1].len(), 16);
        assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes >= 192);
        drop(caches);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }
}
