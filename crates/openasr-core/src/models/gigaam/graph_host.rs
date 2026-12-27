//! Explicit leases for Rust-owned graph input and descriptor vectors.
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote,
    SystemMemoryAllocationTransactionError, SystemMemoryCapacity, SystemMemoryOwner,
};

/// The returned Vec must not be grown beyond the admitted capacity.
pub(super) fn admit_graph_host_vec<T>(
    label: &'static str,
    capacity: usize,
) -> Result<SystemMemoryOwner<Vec<T>>, String> {
    if capacity == 0 || std::mem::size_of::<T>() == 0 {
        return Err("invalid GigaAM host vector shape".into());
    }
    let bytes = capacity
        .checked_mul(std::mem::size_of::<T>())
        .and_then(|n| u64::try_from(n).ok())
        .ok_or("GigaAM host vector size overflow")?;
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM host allocation canceled".into());
    }
    let quote = SystemMemoryAllocationQuote::new(label, bytes, bytes).map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate_transaction(quote, || {
        #[cfg(test)]
        HOST_BUILDS.with(|count| count.set(count.get() + 1));
        let mut values = Vec::<T>::new();
        values
            .try_reserve_exact(capacity)
            .map_err(|_| "GigaAM host vector allocation failed")?;
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM host allocation canceled".into());
        }
        let mut actual = SystemMemoryCapacity::default();
        actual.add_vec(&values, label)?;
        let actual = actual.finish();
        Ok::<_, String>(SystemMemoryAllocationOutcome::new(values, actual, actual))
    })
    .map_err(|e| match e {
        SystemMemoryAllocationTransactionError::Allocation(e) => e,
        SystemMemoryAllocationTransactionError::Capacity(e) => e.to_string(),
    })
}

pub(super) fn admit_graph_host_string(
    label: &'static str,
    value: &str,
) -> Result<SystemMemoryOwner<String>, String> {
    if value.is_empty() {
        return Err("invalid GigaAM host string".into());
    }
    let bytes = u64::try_from(value.len()).map_err(|_| "GigaAM host string size overflow")?;
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM host allocation canceled".into());
    }
    let quote = SystemMemoryAllocationQuote::new(label, bytes, bytes).map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate_transaction(quote, || {
        #[cfg(test)]
        HOST_BUILDS.with(|count| count.set(count.get() + 1));
        let mut output = String::new();
        output
            .try_reserve_exact(value.len())
            .map_err(|_| "GigaAM host string allocation failed")?;
        output.push_str(value);
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err("GigaAM host allocation canceled".into());
        }
        let actual =
            u64::try_from(output.capacity()).map_err(|_| "GigaAM host string capacity overflow")?;
        Ok::<_, String>(SystemMemoryAllocationOutcome::new(output, actual, actual))
    })
    .map_err(|e| match e {
        SystemMemoryAllocationTransactionError::Allocation(e) => e,
        SystemMemoryAllocationTransactionError::Capacity(e) => e.to_string(),
    })
}

pub(super) fn push_admitted<T>(
    values: &mut SystemMemoryOwner<Vec<T>>,
    value: T,
    limit: usize,
) -> Result<(), String> {
    if values.len() >= limit || values.len() >= values.capacity() {
        return Err("GigaAM admitted host vector capacity exceeded".into());
    }
    values.push(value);
    Ok(())
}

pub(super) fn admit_graph_host_copy(values: &[f32]) -> Result<SystemMemoryOwner<Vec<f32>>, String> {
    let mut output = admit_graph_host_vec("gigaam.graph.input", values.len())?;
    output.extend_from_slice(values);
    Ok(output)
}

#[cfg(test)]
thread_local! { static HOST_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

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
    fn root(headroom: u64) -> (NativeExecutionServices, Arc<DeviceMemoryBrokerSet>) {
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
    fn cancellation_refunds_partial_graph_bindings() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (services, broker) = root(0);
        let _scope = install_native_execution_services(&services);
        let cancel = Arc::new(AtomicBool::new(false));
        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&cancel);
        let bind = || -> Result<(), String> {
            let _first = admit_graph_host_copy(&[1., 2.])?;
            cancel.store(true, Ordering::Release);
            let _next = admit_graph_host_string("test.name", "raw.weight")?;
            Ok(())
        };
        assert!(bind().unwrap_err().contains("canceled"));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            Default::default()
        );
    }

    #[test]
    fn checked_host_vectors_refuse_budget_and_refund() {
        let (services, broker) = root(u64::MAX);
        let guard = install_native_execution_services(&services);
        HOST_BUILDS.with(|count| count.set(0));
        assert!(admit_graph_host_vec::<u64>("test", usize::MAX).is_err());
        assert!(admit_graph_host_copy(&[1., 2.]).is_err());
        assert!(admit_graph_host_string("test.name", "raw.weight").is_err());
        HOST_BUILDS.with(|count| assert_eq!(count.get(), 0));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
        drop(guard);
        let (services, broker) = root(0);
        let _guard = install_native_execution_services(&services);
        let values = admit_graph_host_copy(&[1., 2.]).unwrap();
        assert_eq!(values.as_slice(), &[1., 2.]);
        assert!(broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes >= 8);
        let mut descriptors = admit_graph_host_vec::<u64>("test.descriptors", 1).unwrap();
        push_admitted(&mut descriptors, 7, 1).unwrap();
        assert!(push_admitted(&mut descriptors, 8, 1).is_err());
        assert_eq!(descriptors.as_slice(), &[7]);
        drop(descriptors);
        drop(values);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            0
        );
    }
}
