//! Owner-bound admission for ordinary Rust system-memory allocations.
//!
//! The decoder topology is semantic and must never own a physical-memory
//! lease. A concrete runtime owner uses this module to reserve provisional
//! engine-requested capacity, perform one fallible allocation transaction,
//! measure requested container capacities against that quote and a fresh live
//! host snapshot, reconcile upward when allocator rounding exceeds the initial
//! estimate, and finally retain the committed lease beside the allocation.
//! Rust container capacity is not allocator usable-size: allocator metadata,
//! size classes, and fragmentation remain covered by policy headroom.

use std::{
    mem::size_of,
    ops::{Deref, DerefMut},
    sync::Arc,
    time::Instant,
};

use thiserror::Error;

use crate::device::{
    execution_memory::{
        DeviceMemoryBrokerSet, DeviceMemoryReservationBatch, DeviceMemorySnapshot,
        DomainMemoryReconciliation, DomainReservationRequest, MemoryDomainKey,
        MemoryObservationConfidence, MemoryPlanningError,
    },
    execution_policy::ExecutionCandidateFailure,
};

use super::native_execution_services::{
    current_execution_cache_attempt_id, current_memory_reservation_cohort_id,
    current_native_execution_memory_broker, current_native_execution_scope_id,
    current_runtime_receipts, record_current_execution_candidate_failure,
};
use super::runtime_receipts::{RuntimeOwnerGuard, RuntimeOwnerPlacement, RuntimeResourceGuard};

/// Checked accumulator for post-build engine-requested Rust heap capacity.
/// `Vec` storage is measured from container capacity and `size_of::<T>()`, never
/// logical length. This deliberately does not claim allocator physical bytes.
/// Callers recurse through initialized elements to add nested Vec/String
/// payloads; the outer Vec's capacity already accounts for every inline element
/// slot, including spare capacity.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SystemMemoryCapacity {
    bytes: u64,
}

impl SystemMemoryCapacity {
    pub(crate) fn add_vec<T>(&mut self, values: &Vec<T>, label: &str) -> Result<(), String> {
        let bytes = values
            .capacity()
            .checked_mul(size_of::<T>())
            .ok_or_else(|| format!("{label} Vec capacity byte count overflowed"))?;
        self.add_usize(bytes, label)
    }

    pub(crate) fn add_string(&mut self, value: &String, label: &str) -> Result<(), String> {
        self.add_usize(value.capacity(), label)
    }

    pub(crate) fn add_usize(&mut self, bytes: usize, label: &str) -> Result<(), String> {
        let bytes =
            u64::try_from(bytes).map_err(|_| format!("{label} byte count does not fit u64"))?;
        self.add(bytes, label)
    }

    pub(crate) fn add(&mut self, bytes: u64, label: &str) -> Result<(), String> {
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| format!("{label} retained system-memory byte sum overflowed"))?;
        Ok(())
    }

    pub(crate) const fn finish(self) -> u64 {
        self.bytes
    }
}

/// Provisional engine-requested heap-capacity quote submitted before an
/// allocation closure runs.
///
/// `peak_bytes` may exceed `retained_bytes` when construction needs temporary
/// readbacks/staging. The closure reports the corresponding measured values
/// after its transient allocations have been released.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SystemMemoryAllocationQuote {
    pub(crate) resource_id: String,
    pub(crate) peak_bytes: u64,
    pub(crate) retained_bytes: u64,
}

impl SystemMemoryAllocationQuote {
    pub(crate) fn new(
        resource_id: impl Into<String>,
        peak_bytes: u64,
        retained_bytes: u64,
    ) -> Result<Self, SystemMemoryOwnerError> {
        let resource_id = resource_id.into();
        if resource_id.trim().is_empty() {
            return Err(SystemMemoryOwnerError::new(
                "host_state_quote",
                "system-memory resource id must not be empty",
            ));
        }
        if retained_bytes > peak_bytes {
            return Err(SystemMemoryOwnerError::new(
                "host_state_quote",
                format!(
                    "system-memory retained bytes {retained_bytes} exceed peak bytes {peak_bytes}"
                ),
            ));
        }
        Ok(Self {
            resource_id,
            peak_bytes,
            retained_bytes,
        })
    }
}

/// Result of the fallible allocation closure after construction transients
/// have been dropped. These are engine-requested capacity bytes, not allocator
/// usable-size or physical RSS.
#[derive(Debug)]
pub(crate) struct SystemMemoryAllocationOutcome<T> {
    owner: T,
    requested_peak_bytes: u64,
    requested_retained_bytes: u64,
}

/// Separates a materializer's own typed failure from admission/reconciliation
/// failures owned by this module. A prepared-runtime parser or contract error
/// must remain a build error; only the latter arm is a candidate-capacity
/// failure and may advance execution policy.
#[derive(Debug)]
pub(crate) enum SystemMemoryAllocationTransactionError<E> {
    Allocation(E),
    Capacity(SystemMemoryOwnerError),
}

impl<T> SystemMemoryAllocationOutcome<T> {
    pub(crate) const fn new(
        owner: T,
        requested_peak_bytes: u64,
        requested_retained_bytes: u64,
    ) -> Self {
        Self {
            owner,
            requested_peak_bytes,
            requested_retained_bytes,
        }
    }
}

/// A Rust allocation and its committed engine-requested SystemMemory-capacity
/// lease, which follows the allocation's lifetime.
///
/// Field order is intentional: Rust drops fields in declaration order, so the
/// allocation is destroyed before the lease refunds its committed bytes.
#[derive(Debug)]
pub(crate) struct SystemMemoryOwner<T> {
    owner: T,
    _receipt_resource: Option<RuntimeResourceGuard>,
    _receipt_owner: Option<RuntimeOwnerGuard>,
    _lease: Option<DeviceMemoryReservationBatch>,
    committed_requested_bytes: u64,
    retained_cache_weight_bytes: u64,
    dynamic_nested_cache_weight: Option<fn(&T) -> Result<NestedHostCacheWeight, String>>,
}

/// Sum of distinct nested host owners for cache eviction only. These bytes
/// already have broker leases and must never be reserved again. The caller
/// must include each physically owned nested owner exactly once.
#[derive(Default)]
#[allow(dead_code)] // The GigaAM consumer remains behind its integration sentinel.
pub(crate) struct NestedHostCacheWeight(u64);

#[allow(dead_code)] // See NestedHostCacheWeight.
impl NestedHostCacheWeight {
    #[cfg(test)]
    pub(crate) const fn bytes(&self) -> u64 {
        self.0
    }

    pub(crate) fn add_committed_reservation(
        &mut self,
        reservation: &DeviceMemoryReservationBatch,
    ) -> Result<(), String> {
        let bytes = reservation.committed_bytes_in_domain(&MemoryDomainKey::SystemMemory)?;
        self.add_committed_bytes(bytes)
    }

    pub(crate) fn add_committed_bytes(&mut self, bytes: u64) -> Result<(), String> {
        self.0 = self
            .0
            .checked_add(bytes)
            .ok_or_else(|| "nested host cache weight overflow".to_string())?;
        Ok(())
    }

    pub(crate) fn add_owner<T>(&mut self, owner: &SystemMemoryOwner<T>) -> Result<(), String> {
        self.0 = self
            .0
            .checked_add(owner.retained_cache_weight_bytes)
            .ok_or_else(|| "nested host cache weight overflow".to_string())?;
        Ok(())
    }
}

/// Cache-neutral handle for any host object whose admission lease must follow
/// every in-flight clone, independently of the cache keying strategy.
pub(crate) type AdmittedHostObject<T> = Arc<SystemMemoryOwner<T>>;

impl<T> SystemMemoryOwner<T> {
    /// Construct a value which provably owns no admitted system-memory payload
    /// (for example an empty host-cache shape on a resident-only route).
    pub(crate) const fn without_allocation(owner: T) -> Self {
        Self {
            owner,
            _receipt_resource: None,
            _receipt_owner: None,
            _lease: None,
            committed_requested_bytes: 0,
            retained_cache_weight_bytes: 0,
            dynamic_nested_cache_weight: None,
        }
    }

    pub(crate) fn quarantine_lease(&mut self) {
        if let Some(lease) = &mut self._lease {
            lease.quarantine();
        }
    }

    pub(crate) const fn committed_requested_bytes(&self) -> u64 {
        self.committed_requested_bytes
    }

    /// LRU weight, distinct from this owner's own broker reservation.
    pub(crate) const fn retained_cache_weight_bytes(&self) -> u64 {
        self.retained_cache_weight_bytes
    }

    /// Include independently admitted fixed nested host owners in cache sizing
    /// without changing any broker lease. The token is measured from owners.
    #[allow(dead_code)] // The GigaAM consumer remains behind its integration sentinel.
    pub(crate) fn with_fixed_nested_host_cache_weight(
        mut self,
        measure: impl FnOnce(&T) -> Result<NestedHostCacheWeight, String>,
    ) -> Result<Self, String> {
        let nested = measure(&self.owner)?;
        self.retained_cache_weight_bytes = self
            .committed_requested_bytes
            .checked_add(nested.0)
            .ok_or_else(|| "retained host cache weight overflow".to_string())?;
        Ok(self)
    }

    /// Only exclusive actors may install a dynamic probe: they must refresh it
    /// on the owner thread before replying to a mutation or returning idle.
    #[allow(dead_code)] // GigaAM remains behind its integration sentinel.
    pub(crate) fn with_dynamic_nested_host_cache_weight(
        mut self,
        measure: fn(&T) -> Result<NestedHostCacheWeight, String>,
    ) -> Result<Self, String> {
        self.dynamic_nested_cache_weight = Some(measure);
        self.refresh_retained_cache_weight()?;
        Ok(self)
    }

    pub(crate) fn refresh_retained_cache_weight(&mut self) -> Result<u64, String> {
        if let Some(measure) = self.dynamic_nested_cache_weight {
            let nested = measure(&self.owner)?;
            self.retained_cache_weight_bytes = self
                .committed_requested_bytes
                .checked_add(nested.0)
                .ok_or_else(|| "retained host cache weight overflow".to_string())?;
        }
        Ok(self.retained_cache_weight_bytes)
    }

    pub(crate) const fn has_dynamic_cache_weight(&self) -> bool {
        self.dynamic_nested_cache_weight.is_some()
    }

    pub(crate) fn record_receipt_reuse(&self) {
        if let Some(owner) = self._receipt_owner.as_ref() {
            owner.record_reuse(current_execution_cache_attempt_id());
        }
    }

    #[cfg(test)]
    pub(crate) const fn with_committed_requested_bytes_for_test(
        owner: T,
        committed_requested_bytes: u64,
    ) -> Self {
        Self {
            owner,
            _receipt_resource: None,
            _receipt_owner: None,
            _lease: None,
            committed_requested_bytes,
            retained_cache_weight_bytes: committed_requested_bytes,
            dynamic_nested_cache_weight: None,
        }
    }

    /// Reserve, allocate, measure, reconcile, then bind the committed lease to
    /// the actual owner. Production native scopes fail closed if their injected
    /// broker or live host observation is unavailable. Low-level tests outside
    /// a native scope still exercise the allocator without global accounting.
    pub(crate) fn try_allocate(
        quote: SystemMemoryAllocationQuote,
        allocate: impl FnOnce() -> Result<SystemMemoryAllocationOutcome<T>, String>,
    ) -> Result<Self, SystemMemoryOwnerError> {
        match Self::try_allocate_transaction(quote, allocate) {
            Ok(owner) => Ok(owner),
            Err(SystemMemoryAllocationTransactionError::Capacity(error)) => Err(error),
            Err(SystemMemoryAllocationTransactionError::Allocation(reason)) => Err(
                SystemMemoryOwnerError::capacity_failure("host_state_allocate", reason),
            ),
        }
    }

    /// The typed transaction used by shared materialization caches. The
    /// caller's build error is never reclassified as an OOM/capacity failure;
    /// provisional admission and post-build quote-validation failures are.
    pub(crate) fn try_allocate_transaction<E>(
        quote: SystemMemoryAllocationQuote,
        allocate: impl FnOnce() -> Result<SystemMemoryAllocationOutcome<T>, E>,
    ) -> Result<Self, SystemMemoryAllocationTransactionError<E>> {
        let broker = current_native_execution_memory_broker();
        let broker_required = current_native_execution_scope_id().is_some();
        Self::try_allocate_transaction_with(
            quote,
            broker,
            broker_required,
            observe_host_memory,
            allocate,
        )
    }

    #[cfg(test)]
    fn try_allocate_with(
        quote: SystemMemoryAllocationQuote,
        broker: Option<Arc<DeviceMemoryBrokerSet>>,
        broker_required: bool,
        observe: impl FnMut() -> Result<DeviceMemorySnapshot, String>,
        allocate: impl FnOnce() -> Result<SystemMemoryAllocationOutcome<T>, String>,
    ) -> Result<Self, SystemMemoryOwnerError> {
        match Self::try_allocate_transaction_with(quote, broker, broker_required, observe, allocate)
        {
            Ok(owner) => Ok(owner),
            Err(SystemMemoryAllocationTransactionError::Capacity(error)) => Err(error),
            Err(SystemMemoryAllocationTransactionError::Allocation(reason)) => Err(
                SystemMemoryOwnerError::capacity_failure("host_state_allocate", reason),
            ),
        }
    }

    fn try_allocate_transaction_with<E>(
        quote: SystemMemoryAllocationQuote,
        broker: Option<Arc<DeviceMemoryBrokerSet>>,
        broker_required: bool,
        mut observe: impl FnMut() -> Result<DeviceMemorySnapshot, String>,
        allocate: impl FnOnce() -> Result<SystemMemoryAllocationOutcome<T>, E>,
    ) -> Result<Self, SystemMemoryAllocationTransactionError<E>> {
        let Some(broker) = broker else {
            if broker_required || !cfg!(test) {
                return Err(SystemMemoryAllocationTransactionError::Capacity(
                    SystemMemoryOwnerError::capacity_failure(
                        "host_state_admission",
                        "system-memory allocation has no injected process-wide memory broker",
                    ),
                ));
            }
            let outcome = allocate().map_err(SystemMemoryAllocationTransactionError::Allocation)?;
            validate_outcome(&outcome).map_err(SystemMemoryAllocationTransactionError::Capacity)?;
            return Ok(Self::without_allocation(outcome.owner));
        };

        let quoted_peak_bytes = quote.peak_bytes;
        let quoted_retained_bytes = quote.retained_bytes;
        let reservation_cohort = current_memory_reservation_cohort_id();
        let resource_id = quote.resource_id;
        let owner_scope_id = current_native_execution_scope_id();
        let owner_placement = if owner_scope_id.is_some() {
            RuntimeOwnerPlacement::HostNeutral
        } else {
            RuntimeOwnerPlacement::Unknown
        };
        let mut reservation = reserve_host_with_retry(&mut observe, |snapshot_before| {
            broker.try_reserve_batch_for_scope_and_placement(
                vec![DomainReservationRequest {
                    domain: MemoryDomainKey::SystemMemory,
                    snapshot: snapshot_before,
                    peak_bytes: quoted_peak_bytes,
                    retained_bytes: quoted_retained_bytes,
                    observed_peak_bytes: None,
                    // Rust allocator capacity is measured only after construction;
                    // the provisional/exclusive path is what makes reconciliation
                    // safe even when `reserve_exact` rounds upward.
                    requires_reconciliation: true,
                    resource_id: resource_id.clone(),
                    cohort_id: reservation_cohort,
                }],
                owner_scope_id,
                owner_placement,
            )
        })
        .map_err(SystemMemoryAllocationTransactionError::Capacity)?;

        let outcome = allocate().map_err(SystemMemoryAllocationTransactionError::Allocation)?;
        validate_outcome(&outcome).map_err(SystemMemoryAllocationTransactionError::Capacity)?;
        let reconciled_peak_bytes = quoted_peak_bytes.max(outcome.requested_peak_bytes);
        let reconciled_retained_bytes = quoted_retained_bytes.max(outcome.requested_retained_bytes);
        let snapshot_after = observe().map_err(|reason| {
            SystemMemoryAllocationTransactionError::Capacity(
                SystemMemoryOwnerError::capacity_failure("host_state_observe_after", reason),
            )
        })?;
        let observation_confidence = snapshot_after.confidence;
        reservation
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: MemoryDomainKey::SystemMemory,
                // Container capacities are only observable after construction.
                // Never shrink below the shape quote, but let the provisional
                // transaction reconcile allocator rounding or a conservative
                // family counter that was smaller than the measured capacity.
                actual_peak_bytes: reconciled_peak_bytes,
                actual_retained_bytes: reconciled_retained_bytes,
                snapshot_after,
            }])
            .map_err(|error| {
                let reason = error.to_string();
                SystemMemoryAllocationTransactionError::Capacity(
                    SystemMemoryOwnerError::capacity_failure("host_state_reconcile", reason),
                )
            })?;
        let (receipt_owner, receipt_resource) = current_runtime_receipts()
            .filter(|collector| collector.is_available())
            .and_then(|collector| {
                let descriptor = collector.host_neutral_owner_descriptor(
                    "system-memory-owner",
                    None,
                    Some(&resource_id),
                )?;
                let owner = collector.start_owner(descriptor, current_execution_cache_attempt_id());
                let resource = owner.owner_id().and_then(|owner_id| {
                    collector
                        .resource_descriptor(
                            "system-memory",
                            &MemoryDomainKey::SystemMemory,
                            quoted_retained_bytes,
                            reconciled_peak_bytes,
                            reconciled_retained_bytes,
                            crate::device::execution_memory::QuoteConfidence::CommittedUpperBound,
                            Some(observation_confidence),
                        )
                        .and_then(|descriptor| collector.acquire_resource(owner_id, descriptor))
                        .inspect(|resource| {
                            // Receipts are attached after the broker lease has
                            // already committed. Leaving them Reserved would
                            // make shadow comparison charge them as pending.
                            resource.set_state(
                                crate::models::runtime_receipts::RuntimeResourceState::Committed,
                            );
                        })
                });
                Some((Some(owner), resource))
            })
            .unwrap_or((None, None));
        Ok(Self {
            owner: outcome.owner,
            _receipt_resource: receipt_resource,
            _receipt_owner: receipt_owner,
            _lease: Some(reservation),
            committed_requested_bytes: reconciled_retained_bytes,
            retained_cache_weight_bytes: reconciled_retained_bytes,
            dynamic_nested_cache_weight: None,
        })
    }
}

impl SystemMemoryOwner<()> {
    /// Atomically reserves SystemMemory capacity for fallible allocations made
    /// by an invocation whose individual containers cannot own the broker
    /// lease. The returned guard must outlive every covered allocation.
    pub(crate) fn try_reserve_invocation(
        resource_id: impl Into<String>,
        bytes: u64,
    ) -> Result<Self, SystemMemoryOwnerError> {
        if bytes == 0 {
            return Ok(Self::without_allocation(()));
        }
        let quote = SystemMemoryAllocationQuote::new(resource_id, bytes, bytes)?;
        Self::try_allocate(quote, || {
            Ok(SystemMemoryAllocationOutcome::new((), bytes, bytes))
        })
    }
}

impl<T> Deref for SystemMemoryOwner<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.owner
    }
}

impl<T> DerefMut for SystemMemoryOwner<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.owner
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{stage}: {reason}")]
pub(crate) struct SystemMemoryOwnerError {
    stage: &'static str,
    reason: String,
}

impl SystemMemoryOwnerError {
    fn new(stage: &'static str, reason: impl Into<String>) -> Self {
        Self {
            stage,
            reason: reason.into(),
        }
    }

    pub(crate) fn capacity_failure(stage: &'static str, reason: impl Into<String>) -> Self {
        let reason = reason.into();
        record_capacity_failure(stage, &reason);
        Self::new(stage, reason)
    }
}

fn validate_outcome<T>(
    outcome: &SystemMemoryAllocationOutcome<T>,
) -> Result<(), SystemMemoryOwnerError> {
    if outcome.requested_retained_bytes > outcome.requested_peak_bytes {
        return fail(
            "host_state_measure",
            format!(
                "requested retained bytes {} exceed requested peak bytes {}",
                outcome.requested_retained_bytes, outcome.requested_peak_bytes
            ),
        );
    }
    Ok(())
}

/// Activation forecasts and real host allocations encounter the same transient
/// gate. Only retry contention, with a fresh observation after each bounded wait.
fn reserve_host_with_retry<T>(
    mut observe: impl FnMut() -> Result<DeviceMemorySnapshot, String>,
    mut reserve: impl FnMut(DeviceMemorySnapshot) -> Result<T, MemoryPlanningError>,
) -> Result<T, SystemMemoryOwnerError> {
    use crate::ggml_runtime::backend_memory_admission::NativeMemoryAdmissionPlan as Plan;
    let deadline = Instant::now() + Plan::DOMAIN_BUSY_WAIT;
    let mut delay = Plan::DOMAIN_BUSY_INITIAL_BACKOFF;
    loop {
        let snapshot = observe().map_err(|reason| {
            SystemMemoryOwnerError::capacity_failure("host_state_observe_before", reason)
        })?;
        let error = match reserve(snapshot) {
            Ok(reservation) => return Ok(reservation),
            Err(error) => error,
        };
        if matches!(error, MemoryPlanningError::DeviceDomainBusy { .. })
            && Plan::wait_for_domain_busy_retry(deadline, &mut delay)
                .map_err(|e| SystemMemoryOwnerError::new("host_state_admission", e.to_string()))?
        {
            continue;
        }
        return Err(SystemMemoryOwnerError::capacity_failure(
            "host_state_admission",
            error.to_string(),
        ));
    }
}

/// The first attempt uses the quoted snapshot. A retry may narrow its limits,
/// but cannot upgrade the backend's original budget or confidence.
pub(super) fn reserve_host_activation<T>(
    quote: DeviceMemorySnapshot,
    reserve: impl FnMut(DeviceMemorySnapshot) -> Result<T, MemoryPlanningError>,
) -> Result<T, String> {
    let mut first = Some(quote);
    reserve_host_with_retry(
        || {
            if let Some(snapshot) = first.take() {
                return Ok(snapshot);
            }
            let live = observe_host_memory()?;
            Ok(DeviceMemorySnapshot {
                free_bytes: quote.free_bytes.min(live.free_bytes),
                total_bytes: quote.total_bytes.min(live.total_bytes),
                confidence: quote.confidence,
            })
        },
        reserve,
    )
    .map_err(|error| format!("candidate activation reserve: {error}"))
}

fn observe_host_memory() -> Result<DeviceMemorySnapshot, String> {
    let total_bytes = crate::host::host_total_memory_bytes()
        .ok_or_else(|| "host total-memory observation is unavailable".to_string())?;
    let free_bytes = crate::host::host_available_memory_bytes()
        .ok_or_else(|| "host available-memory observation is unavailable".to_string())?;
    Ok(DeviceMemorySnapshot {
        free_bytes,
        total_bytes,
        confidence: MemoryObservationConfidence::DeviceSnapshot,
    })
}

fn fail<T>(stage: &'static str, reason: impl Into<String>) -> Result<T, SystemMemoryOwnerError> {
    Err(SystemMemoryOwnerError::capacity_failure(stage, reason))
}

fn record_capacity_failure(stage: &'static str, reason: &str) {
    record_current_execution_candidate_failure(ExecutionCandidateFailure::capacity(
        stage,
        reason.to_string(),
    ));
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    use std::{thread, time::Duration};

    use crate::device::execution_memory::{DeviceMemoryPolicy, DeviceMemoryUsage};

    use super::*;

    fn snapshot(free_bytes: u64) -> DeviceMemorySnapshot {
        DeviceMemorySnapshot {
            free_bytes,
            total_bytes: 256,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        }
    }

    fn test_broker() -> Arc<DeviceMemoryBrokerSet> {
        Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }))
    }

    #[test]
    fn canceled_host_contention_does_not_allocate_or_consume_a_second_snapshot() {
        let broker = test_broker();
        let _holder = broker
            .try_reserve_batch(vec![DomainReservationRequest {
                domain: MemoryDomainKey::SystemMemory,
                snapshot: snapshot(200),
                peak_bytes: 16,
                retained_bytes: 16,
                observed_peak_bytes: None,
                requires_reconciliation: true,
                resource_id: "other".to_owned(),
                cohort_id: None,
            }])
            .unwrap();
        let control = Arc::new(crate::TranscriptionControl::new());
        let _armed = control.arm_for_native_decode();
        let mut count = 0;
        let err = SystemMemoryOwner::<()>::try_allocate_with(
            SystemMemoryAllocationQuote::new("waiting", 16, 16).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || {
                count += 1;
                control.request_cancel();
                Ok(snapshot(200))
            },
            || panic!("a canceled request must not allocate"),
        )
        .expect_err("canceled");
        assert_eq!(count, 1);
        assert!(err.reason.contains("canceled"));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            16
        );
    }

    #[test]
    fn pending_allocation_excludes_a_competing_system_memory_candidate() {
        let broker = test_broker();
        let competing_broker = Arc::clone(&broker);
        let quote = SystemMemoryAllocationQuote::new("test.first", 96, 96).unwrap();
        let owner = SystemMemoryOwner::try_allocate_with(
            quote,
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(200)),
            move || {
                let rejected = competing_broker.try_reserve_batch(vec![DomainReservationRequest {
                    domain: MemoryDomainKey::SystemMemory,
                    snapshot: snapshot(200),
                    peak_bytes: 96,
                    retained_bytes: 96,
                    observed_peak_bytes: None,
                    requires_reconciliation: true,
                    resource_id: "test.competing".to_string(),
                    cohort_id: None,
                }]);
                assert!(matches!(
                    rejected,
                    Err(MemoryPlanningError::DeviceDomainBusy { .. })
                ));
                let mut bytes = Vec::new();
                bytes
                    .try_reserve_exact(96)
                    .map_err(|error| error.to_string())?;
                bytes.resize(96, 0_u8);
                let actual = bytes.capacity() as u64;
                Ok(SystemMemoryAllocationOutcome::new(bytes, actual, actual))
            },
        )
        .unwrap();
        let usage = broker.usage(&MemoryDomainKey::SystemMemory);
        assert_eq!(usage.pending_bytes, 0);
        assert_eq!(usage.committed_bytes, owner.capacity() as u64);
        drop(owner);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn nested_pre_admitted_owner_is_not_charged_twice_and_drops_with_parent() {
        struct DropProbe {
            broker: Arc<DeviceMemoryBrokerSet>,
            lease_live_at_drop: Arc<AtomicBool>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                self.lease_live_at_drop.store(
                    self.broker
                        .usage(&MemoryDomainKey::SystemMemory)
                        .committed_bytes
                        > 0,
                    Ordering::SeqCst,
                );
            }
        }
        let broker = test_broker();
        let lease_live_at_drop = Arc::new(AtomicBool::new(false));
        let probe = DropProbe {
            broker: Arc::clone(&broker),
            lease_live_at_drop: Arc::clone(&lease_live_at_drop),
        };
        let inner = SystemMemoryOwner::try_allocate_with(
            SystemMemoryAllocationQuote::new("nested.inner", 64, 64).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(200)),
            || {
                let mut bytes = Vec::<u8>::new();
                bytes.try_reserve_exact(64).map_err(|e| e.to_string())?;
                let actual = bytes.capacity() as u64;
                Ok(SystemMemoryAllocationOutcome::new(bytes, actual, actual))
            },
        )
        .unwrap();
        let inner_bytes = inner.committed_requested_bytes();
        let ran = std::cell::Cell::new(false);
        let denied = SystemMemoryOwner::<Vec<u8>>::try_allocate_with(
            SystemMemoryAllocationQuote::new("nested.low", 16, 16).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(0)),
            || {
                ran.set(true);
                Ok(SystemMemoryAllocationOutcome::new(Vec::new(), 0, 0))
            },
        );
        assert!(denied.is_err());
        assert!(!ran.get());
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            inner_bytes
        );
        let outer = SystemMemoryOwner::try_allocate_with(
            SystemMemoryAllocationQuote::new("nested.outer", 16, 16).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(200)),
            move || {
                let mut bytes = Vec::<u8>::new();
                bytes.try_reserve_exact(16).map_err(|e| e.to_string())?;
                let actual = bytes.capacity() as u64;
                // The inner owner carries its own lease. Only the new outer
                // Vec belongs in this transaction's measured capacity.
                Ok(SystemMemoryAllocationOutcome::new(
                    (inner, bytes, probe),
                    actual,
                    actual,
                ))
            },
        )
        .unwrap();
        let outer_bytes = outer.committed_requested_bytes();
        let outer = outer
            .with_fixed_nested_host_cache_weight(|owner| {
                let mut weight = NestedHostCacheWeight::default();
                weight.add_owner(&owner.0)?;
                Ok(weight)
            })
            .unwrap();
        assert_eq!(outer.committed_requested_bytes(), outer_bytes);
        assert_eq!(
            outer.retained_cache_weight_bytes(),
            inner_bytes + outer_bytes
        );
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            inner_bytes + outer_bytes
        );
        drop(outer);
        assert!(lease_live_at_drop.load(Ordering::SeqCst));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn nested_cache_weight_overflow_fails_closed() {
        let nested = SystemMemoryOwner::with_committed_requested_bytes_for_test((), u64::MAX);
        let outer = SystemMemoryOwner::with_committed_requested_bytes_for_test(nested, 1);
        let result = outer.with_fixed_nested_host_cache_weight(|nested| {
            let mut weight = NestedHostCacheWeight::default();
            weight.add_owner(nested)?;
            Ok(weight)
        });
        assert!(result.is_err());
    }

    #[test]
    fn shipped_allocate_commits_receipts_that_cover_the_broker_lease() {
        let services =
            crate::models::native_execution_services::NativeExecutionServices::new_with_broker(
                Arc::new(crate::device::execution_policy::DefaultExecutionPolicyResolver),
                test_broker(),
            )
            .expect("native execution services must construct for receipt shadow tests");
        let _guard =
            crate::models::native_execution_services::install_native_execution_services(&services);
        let quote = SystemMemoryAllocationQuote::new("test.shadow-owner", 96, 96).unwrap();
        let owner = SystemMemoryOwner::try_allocate_with(
            quote,
            Some(Arc::clone(services.memory_broker())),
            true,
            || Ok(snapshot(200)),
            || Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 96], 96, 96)),
        )
        .unwrap();
        let snapshot = services.runtime_receipts().snapshot();
        assert_eq!(snapshot.live_owners.len(), 1);
        let resource = snapshot.live_owners[0]
            .resources
            .values()
            .next()
            .expect("system-memory owner must publish a resource receipt");
        assert_eq!(
            resource.state,
            crate::models::runtime_receipts::RuntimeResourceState::Committed
        );
        assert_eq!(
            resource.descriptor.retained,
            crate::models::runtime_receipts::RuntimeReceiptMetric::Known(96)
        );
        assert_eq!(
            services
                .runtime_receipts()
                .reconcile_live_leases(services.memory_broker()),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        drop(owner);
        assert_eq!(
            services
                .runtime_receipts()
                .reconcile_live_leases(services.memory_broker()),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        assert!(
            services
                .runtime_receipts()
                .snapshot()
                .live_owners
                .is_empty()
        );
    }

    #[test]
    fn independent_service_roots_reconcile_only_their_scoped_broker_leases() {
        let broker = test_broker();
        let first =
            crate::models::native_execution_services::NativeExecutionServices::new_with_broker(
                Arc::new(crate::device::execution_policy::DefaultExecutionPolicyResolver),
                Arc::clone(&broker),
            )
            .unwrap();
        let second =
            crate::models::native_execution_services::NativeExecutionServices::new_with_broker(
                Arc::new(crate::device::execution_policy::DefaultExecutionPolicyResolver),
                Arc::clone(&broker),
            )
            .unwrap();
        let first_owner = {
            let _guard =
                crate::models::native_execution_services::install_native_execution_services(&first);
            SystemMemoryOwner::try_allocate_with(
                SystemMemoryAllocationQuote::new("test.scope-first", 96, 96).unwrap(),
                Some(Arc::clone(&broker)),
                true,
                || Ok(snapshot(220)),
                || Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 96], 96, 96)),
            )
            .unwrap()
        };
        let second_owner = {
            let _guard =
                crate::models::native_execution_services::install_native_execution_services(
                    &second,
                );
            SystemMemoryOwner::try_allocate_with(
                SystemMemoryAllocationQuote::new("test.scope-second", 64, 64).unwrap(),
                Some(Arc::clone(&broker)),
                true,
                || Ok(snapshot(180)),
                || Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 64], 64, 64)),
            )
            .unwrap()
        };

        assert_eq!(
            first.runtime_receipts().reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        assert_eq!(
            second.runtime_receipts().reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            160
        );

        drop(first_owner);
        assert_eq!(
            first.runtime_receipts().reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        assert_eq!(
            second.runtime_receipts().reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        drop(second_owner);
    }

    #[test]
    fn pending_allocation_excludes_a_concurrent_system_memory_candidate() {
        let broker = test_broker();
        let allocating_broker = Arc::clone(&broker);
        let (pending_tx, pending_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let allocating = thread::spawn(move || {
            let owner = SystemMemoryOwner::try_allocate_with(
                SystemMemoryAllocationQuote::new("test.concurrent-first", 96, 96).unwrap(),
                Some(allocating_broker),
                true,
                || Ok(snapshot(200)),
                move || {
                    pending_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 96], 96, 96))
                },
            )
            .unwrap();
            drop(owner);
        });

        pending_rx.recv().unwrap();
        let rejected = broker.try_reserve_batch(vec![DomainReservationRequest {
            domain: MemoryDomainKey::SystemMemory,
            snapshot: snapshot(200),
            peak_bytes: 96,
            retained_bytes: 96,
            observed_peak_bytes: None,
            requires_reconciliation: true,
            resource_id: "test.concurrent-competing".to_string(),
            cohort_id: None,
        }]);
        assert!(matches!(
            rejected,
            Err(MemoryPlanningError::DeviceDomainBusy { .. })
        ));
        release_tx.send(()).unwrap();
        allocating.join().unwrap();
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn concurrent_owner_waits_for_provisional_gate_then_reobserves_and_succeeds() {
        let broker = test_broker();
        let allocating_broker = Arc::clone(&broker);
        let waiting_broker = Arc::clone(&broker);
        let (pending_tx, pending_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (allocated_tx, allocated_rx) = mpsc::channel();

        let allocating = thread::spawn(move || {
            let owner = SystemMemoryOwner::try_allocate_with(
                SystemMemoryAllocationQuote::new("test.wait-first", 64, 64).unwrap(),
                Some(allocating_broker),
                true,
                || Ok(snapshot(256)),
                move || {
                    pending_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 64], 64, 64))
                },
            )
            .unwrap();
            drop(owner);
        });

        pending_rx.recv().unwrap();
        let waiting = thread::spawn(move || {
            let owner = SystemMemoryOwner::try_allocate_with(
                SystemMemoryAllocationQuote::new("test.wait-second", 64, 64).unwrap(),
                Some(waiting_broker),
                true,
                || Ok(snapshot(256)),
                || Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 64], 64, 64)),
            )
            .unwrap();
            allocated_tx.send(()).unwrap();
            drop(owner);
        });

        assert!(matches!(
            allocated_rx.recv_timeout(Duration::from_millis(20)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        release_tx.send(()).unwrap();
        allocated_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("the waiting owner should retry after the provisional gate clears");
        allocating.join().unwrap();
        waiting.join().unwrap();
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    struct DropProbe {
        broker: Arc<DeviceMemoryBrokerSet>,
        allocation_dropped_before_lease: Arc<AtomicBool>,
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.allocation_dropped_before_lease.store(
                self.broker
                    .usage(&MemoryDomainKey::SystemMemory)
                    .committed_bytes
                    != 0,
                Ordering::SeqCst,
            );
        }
    }

    #[test]
    fn allocation_drops_before_its_committed_lease_refunds_bytes() {
        let broker = test_broker();
        let observed = Arc::new(AtomicBool::new(false));
        let probe = DropProbe {
            broker: Arc::clone(&broker),
            allocation_dropped_before_lease: Arc::clone(&observed),
        };
        let owner = SystemMemoryOwner::try_allocate_with(
            SystemMemoryAllocationQuote::new("test.drop-order", 1, 1).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(200)),
            || Ok(SystemMemoryAllocationOutcome::new(probe, 1, 1)),
        )
        .unwrap();
        drop(owner);
        assert!(observed.load(Ordering::SeqCst));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn measured_peak_may_exceed_retained_after_transients_drop() {
        let broker = test_broker();
        let owner = SystemMemoryOwner::try_allocate_with(
            SystemMemoryAllocationQuote::new("test.transient", 128, 64).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(128)),
            || Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 64], 128, 64)),
        )
        .unwrap();
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            64
        );
        drop(owner);
    }

    #[test]
    fn smaller_requested_capacity_does_not_shrink_the_committed_quote() {
        let broker = test_broker();
        let owner = SystemMemoryOwner::try_allocate_with(
            SystemMemoryAllocationQuote::new("test.no-shrink", 128, 96).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(200)),
            || Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 32], 32, 32)),
        )
        .unwrap();
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            96
        );
        drop(owner);
    }

    #[test]
    fn requested_capacity_above_the_provisional_quote_reconciles_upward() {
        let broker = test_broker();
        let owner = SystemMemoryOwner::try_allocate_with(
            SystemMemoryAllocationQuote::new("test.quote-violation", 64, 64).unwrap(),
            Some(Arc::clone(&broker)),
            true,
            || Ok(snapshot(200)),
            || Ok(SystemMemoryAllocationOutcome::new(vec![0_u8; 65], 65, 65)),
        )
        .expect("provisional owner reconciles allocator rounding");
        assert_eq!(owner.committed_requested_bytes(), 65);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            65
        );
        drop(owner);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }
}
