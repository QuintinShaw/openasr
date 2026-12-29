//! Physical-memory planning and process-wide byte reservations.
//!
//! Decoder topology answers *what state is semantically required*.  This
//! module answers a different question: whether one concrete execution
//! candidate can commit the backend buffers for that state, its weights, and
//! the largest simultaneously-live workspace without OpenASR racing itself.
//!
//! A reservation never promises that an open desktop GPU cannot still OOM:
//! another process may allocate after the memory snapshot, and backend-private
//! pools may only provide an upper bound.  Allocation failures therefore stay
//! typed and recoverable by the execution-policy layer.  What the broker does
//! guarantee is that two OpenASR sessions sharing a physical memory domain
//! cannot both pass admission against the same bytes.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

use thiserror::Error;

use super::pack_weight_residency::{
    PackWeightMappingIdentity, PackWeightResidencies, PackWeightResidencyHandle,
    PackWeightResidencyKey, join_pack_weight_residency,
};

use crate::models::native_execution_services::NativeExecutionScopeId;
use crate::models::runtime_receipts::{
    RuntimeOwnerDescriptor, RuntimeOwnerGuard, RuntimeOwnerPlacement, RuntimeReceiptCollector,
    RuntimeReceiptMetric, RuntimeResourceDescriptor, RuntimeResourceGuard, RuntimeResourceState,
};

/// Physical budget identity. Multiple APIs exposing the same PCI device must
/// resolve to the same key before asking the broker.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MemoryDomainKey {
    DedicatedDevice {
        physical_device: PhysicalDeviceKey,
        heap_index: u32,
    },
    /// Ordinary host allocations and every integrated accelerator drawing
    /// from the same physical RAM. Keeping one key is essential: a CPU
    /// session and a Metal/UMA session must not each admit against the full
    /// system-memory budget independently.
    SystemMemory,
}

impl fmt::Display for MemoryDomainKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DedicatedDevice {
                physical_device,
                heap_index,
            } => write!(f, "device/{physical_device}/heap-{heap_index}"),
            Self::SystemMemory => f.write_str("system-memory"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PhysicalDeviceKey(String);

impl PhysicalDeviceKey {
    pub fn new(value: impl Into<String>) -> Result<Self, MemoryPlanningError> {
        let value = value.into().trim().to_ascii_lowercase();
        if value.is_empty() {
            return Err(MemoryPlanningError::EmptyPhysicalDeviceKey);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Identity shared by every nested memory transaction in one execution
/// candidate attempt.
///
/// It is not a separate budget namespace: every cohort still charges the same
/// physical-domain ledger. It proves two things:
///
/// - a nested reservation may enter a provisional domain already held by this
///   candidate's exclusive reconciliation gate;
/// - a later file-backed residency request that fits inside this candidate's
///   already-pending host-import envelope does not add a second SystemMemory
///   charge for the same open mapping. GPU weight buffers reserve their own
///   VRAM at allocation time and do not consume an activation forecast.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct MemoryReservationCohortId(u64);

impl MemoryReservationCohortId {
    pub(crate) const fn new(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Display for PhysicalDeviceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Quality of a live memory observation supplied by a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum MemoryObservationConfidence {
    /// Backend/driver reports current free and total bytes for the target heap.
    DeviceSnapshot,
    /// A working-set budget (for example Metal), not raw physical free pages.
    WorkingSetBudget,
    /// Only a total heap size is known; `free_bytes` is a heuristic.
    Heuristic,
    Unknown,
}

impl MemoryObservationConfidence {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceSnapshot => "device-snapshot",
            Self::WorkingSetBudget => "working-set-budget",
            Self::Heuristic => "heuristic",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemorySnapshot {
    pub free_bytes: u64,
    pub total_bytes: u64,
    pub confidence: MemoryObservationConfidence,
}

impl DeviceMemorySnapshot {
    pub fn normalized(self) -> Result<Self, MemoryPlanningError> {
        if self.total_bytes == 0 {
            return Err(MemoryPlanningError::InvalidMemorySnapshot {
                free_bytes: self.free_bytes,
                total_bytes: self.total_bytes,
            });
        }
        Ok(Self {
            // Several backend APIs have historically underflowed their
            // working-set subtraction. Never let an impossible free > total
            // observation inflate admission.
            free_bytes: self.free_bytes.min(self.total_bytes),
            ..self
        })
    }
}

/// Whether a quote describes backend-requested bytes or a physical commitment
/// upper bound.  The distinction is part of the type so diagnostics and tests
/// cannot accidentally relabel requested Vulkan/CUDA bytes as exact VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum QuoteConfidence {
    ExactCommitted,
    CommittedUpperBound,
    /// The backend can price every engine-controlled allocation, but some
    /// backend/driver-private commitment is only an estimate. Admission may
    /// use the estimate transactionally, but the reservation cannot become a
    /// committed lease until live post-allocation statistics reconcile it.
    Provisional,
    Unknown,
}

impl QuoteConfidence {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactCommitted => "exact-committed",
            Self::CommittedUpperBound => "committed-upper-bound",
            Self::Provisional => "provisional",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AllocationLifetime {
    BackendGlobal,
    PackShared,
    RunnerRetainedHighWater,
    SessionResident,
    PhaseTransient,
    StepTransient,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExecutionPhase {
    ModelLoad = 0,
    Encoder = 1,
    Adaptor = 2,
    DecoderPrefill = 3,
    DecoderStep = 4,
    SpeakerAttribution = 5,
}

impl ExecutionPhase {
    const ALL: [Self; 6] = [
        Self::ModelLoad,
        Self::Encoder,
        Self::Adaptor,
        Self::DecoderPrefill,
        Self::DecoderStep,
        Self::SpeakerAttribution,
    ];

    const fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// Compact phase membership for one allocation. Persistent resources simply
/// include every phase in which they remain alive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhaseSet(u8);

impl PhaseSet {
    pub const ALL: Self = Self((1 << 6) - 1);

    pub const fn one(phase: ExecutionPhase) -> Self {
        Self(phase.bit())
    }

    pub const fn range(first: ExecutionPhase, last: ExecutionPhase) -> Self {
        let first = first as u8;
        let last = last as u8;
        if first > last {
            return Self(0);
        }
        let width = last - first + 1;
        Self((((1_u16 << width) - 1) << first) as u8)
    }

    pub const fn contains(self, phase: ExecutionPhase) -> bool {
        self.0 & phase.bit() != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryClaim {
    pub resource_id: String,
    pub domain: MemoryDomainKey,
    /// Logical payload OpenASR asks the backend to make addressable. This is a
    /// diagnostic quantity, not a physical-memory estimate: alignment,
    /// allocator blocks, imports, and cache reuse can all make it differ from
    /// the incremental commitment below.
    pub requested_bytes: u64,
    /// Maximum *additional* physical commitment while this resource is being
    /// established. Existing cached ownership is excluded and remains charged
    /// to its existing lease.
    pub incremental_peak_bytes: Option<u64>,
    /// Additional physical commitment retained by this resource's owner after
    /// its allocation phase completes. Transient workspaces use zero.
    pub incremental_retained_bytes: Option<u64>,
    pub confidence: QuoteConfidence,
    pub lifetime: AllocationLifetime,
    pub phases: PhaseSet,
}

impl MemoryClaim {
    fn validated_bytes(&self) -> Result<(u64, u64), MemoryPlanningError> {
        if self.resource_id.trim().is_empty() {
            return Err(MemoryPlanningError::EmptyResourceId);
        }
        if self.phases.is_empty() {
            return Err(MemoryPlanningError::EmptyPhaseSet {
                resource_id: self.resource_id.clone(),
            });
        }
        if self.confidence == QuoteConfidence::Unknown {
            return Err(MemoryPlanningError::CapacityUnproven {
                resource_id: self.resource_id.clone(),
            });
        }
        let peak = self.incremental_peak_bytes.ok_or_else(|| {
            MemoryPlanningError::InvalidCommitmentBound {
                resource_id: self.resource_id.clone(),
                incremental_peak_bytes: self.incremental_peak_bytes,
                incremental_retained_bytes: self.incremental_retained_bytes,
            }
        })?;
        let retained = self.incremental_retained_bytes.ok_or_else(|| {
            MemoryPlanningError::InvalidCommitmentBound {
                resource_id: self.resource_id.clone(),
                incremental_peak_bytes: self.incremental_peak_bytes,
                incremental_retained_bytes: self.incremental_retained_bytes,
            }
        })?;
        if retained > peak {
            return Err(MemoryPlanningError::InvalidCommitmentBound {
                resource_id: self.resource_id.clone(),
                incremental_peak_bytes: self.incremental_peak_bytes,
                incremental_retained_bytes: self.incremental_retained_bytes,
            });
        }
        Ok((peak, retained))
    }
}

/// One physical domain's phase-aware incremental requirement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainFootprint {
    pub domain: MemoryDomainKey,
    pub peak_bytes: u64,
    pub retained_bytes: u64,
    pub requires_reconciliation: bool,
    pub resource_ids: Vec<String>,
}

/// Phase-aware footprint. Non-overlapping encoder/decode workspaces are never
/// summed; retained resources appear in every phase in which their owner is
/// alive and therefore naturally contribute to the right peak.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AllocationFootprint {
    claims: Vec<MemoryClaim>,
}

impl AllocationFootprint {
    pub fn new(claims: Vec<MemoryClaim>) -> Self {
        Self { claims }
    }

    pub fn claims(&self) -> &[MemoryClaim] {
        &self.claims
    }

    pub fn domain_footprints(&self) -> Result<Vec<DomainFootprint>, MemoryPlanningError> {
        let mut by_domain: BTreeMap<MemoryDomainKey, Vec<&MemoryClaim>> = BTreeMap::new();
        for claim in &self.claims {
            // Validate even claims in a phase that never becomes the maximum;
            // malformed quotes must not hide behind a larger valid claim.
            claim.validated_bytes()?;
            by_domain
                .entry(claim.domain.clone())
                .or_default()
                .push(claim);
        }

        let mut footprints = Vec::with_capacity(by_domain.len());
        for (domain, claims) in by_domain {
            let mut peak = 0_u64;
            let mut retained = 0_u64;
            let mut requires_reconciliation = false;
            let mut resource_ids = Vec::with_capacity(claims.len());
            for claim in &claims {
                requires_reconciliation |= claim.confidence == QuoteConfidence::Provisional;
                resource_ids.push(claim.resource_id.clone());
            }
            resource_ids.sort();
            resource_ids.dedup();

            for phase in ExecutionPhase::ALL {
                let mut phase_peak = 0_u64;
                let mut phase_retained = 0_u64;
                for claim in claims
                    .iter()
                    .copied()
                    .filter(|claim| claim.phases.contains(phase))
                {
                    let (claim_peak, claim_retained) = claim.validated_bytes()?;
                    phase_peak = phase_peak.checked_add(claim_peak).ok_or(
                        MemoryPlanningError::ArithmeticOverflow {
                            operation: "phase footprint peak sum",
                        },
                    )?;
                    phase_retained = phase_retained.checked_add(claim_retained).ok_or(
                        MemoryPlanningError::ArithmeticOverflow {
                            operation: "phase footprint retained sum",
                        },
                    )?;
                }
                peak = peak.max(phase_peak);
                retained = retained.max(phase_retained);
            }
            if retained > peak {
                return Err(MemoryPlanningError::InvalidDomainFootprint {
                    domain,
                    peak_bytes: peak,
                    retained_bytes: retained,
                });
            }
            footprints.push(DomainFootprint {
                domain,
                peak_bytes: peak,
                retained_bytes: retained,
                requires_reconciliation,
                resource_ids,
            });
        }
        Ok(footprints)
    }

    pub fn peak_bytes(&self, domain: &MemoryDomainKey) -> Result<u64, MemoryPlanningError> {
        Ok(self
            .domain_footprints()?
            .into_iter()
            .find(|footprint| &footprint.domain == domain)
            .map_or(0, |footprint| footprint.peak_bytes))
    }

    pub fn retained_bytes(&self, domain: &MemoryDomainKey) -> Result<u64, MemoryPlanningError> {
        Ok(self
            .domain_footprints()?
            .into_iter()
            .find(|footprint| &footprint.domain == domain)
            .map_or(0, |footprint| footprint.retained_bytes))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemoryPolicy {
    /// Fraction of the reported total the engine may ever own, in basis points.
    pub maximum_owned_basis_points: u16,
    /// Absolute driver/external-process reserve.
    pub minimum_headroom_bytes: u64,
}

impl Default for DeviceMemoryPolicy {
    fn default() -> Self {
        Self {
            maximum_owned_basis_points: 9_500,
            minimum_headroom_bytes: 256 * 1024 * 1024,
        }
    }
}

impl DeviceMemoryPolicy {
    fn limits(self, snapshot: DeviceMemorySnapshot) -> Result<(u64, u64), MemoryPlanningError> {
        if self.maximum_owned_basis_points == 0 || self.maximum_owned_basis_points > 10_000 {
            return Err(MemoryPlanningError::InvalidOwnedFraction {
                basis_points: self.maximum_owned_basis_points,
            });
        }
        let snapshot = snapshot.normalized()?;
        let policy_ceiling = u128::from(snapshot.total_bytes)
            .checked_mul(u128::from(self.maximum_owned_basis_points))
            .ok_or(MemoryPlanningError::ArithmeticOverflow {
                operation: "device policy ceiling",
            })?
            / 10_000;
        let policy_ceiling =
            u64::try_from(policy_ceiling).map_err(|_| MemoryPlanningError::ArithmeticOverflow {
                operation: "device policy ceiling conversion",
            })?;
        let observed_ceiling = snapshot
            .free_bytes
            .saturating_sub(self.minimum_headroom_bytes);
        Ok((policy_ceiling, observed_ceiling))
    }
}

fn merge_candidate_snapshots(
    left: DeviceMemorySnapshot,
    right: DeviceMemorySnapshot,
) -> DeviceMemorySnapshot {
    let confidence_rank = |confidence| match confidence {
        MemoryObservationConfidence::DeviceSnapshot => 3,
        MemoryObservationConfidence::WorkingSetBudget => 2,
        MemoryObservationConfidence::Heuristic => 1,
        MemoryObservationConfidence::Unknown => 0,
    };
    DeviceMemorySnapshot {
        free_bytes: left.free_bytes.min(right.free_bytes),
        total_bytes: left.total_bytes.min(right.total_bytes),
        confidence: if confidence_rank(left.confidence) <= confidence_rank(right.confidence) {
            left.confidence
        } else {
            right.confidence
        },
    }
}

#[derive(Debug, Default)]
struct DomainAccount {
    pending_bytes: u64,
    /// Bytes of [`Self::pending_bytes`] that still require live free/observed
    /// capacity. File-backed already-open mappings charge policy but not this
    /// counter: their clean pages are reclaimable and must not starve a later
    /// tiny anonymous host allocation in the same domain.
    observed_pending_bytes: u64,
    pending_bytes_by_cohort: HashMap<ReservationCohortKey, u64>,
    observed_pending_bytes_by_cohort: HashMap<ReservationCohortKey, u64>,
    committed_bytes: u64,
    unreclaimable_bytes: u64,
    /// Number of child reservations from the one provisional candidate that
    /// still hold this domain's admission gate. While non-zero no unrelated
    /// candidate may enter the domain, even with a zero-byte request.
    exclusive_pending_children: u32,
    exclusive_pending_cohort: Option<ReservationCohortKey>,
    quarantined: bool,
    /// Why this domain is quarantined. Device-failure quarantines may recover
    /// when a later healthy DedicatedDevice snapshot proves a usable heap.
    /// Ledger corruption stays sticky until process restart.
    quarantine_kind: DomainQuarantineKind,
    by_scope: HashMap<NativeExecutionScopeId, ScopedDomainAccount>,
    /// Distinct open mappings can participate in one activation cohort (ASR
    /// plus auxiliary stages). Residency consumes only its exact mapping.
    mapping_envelopes: HashMap<PackWeightMappingIdentity, MappingEnvelope>,
    /// Exact embedded-host activation forecasts. Their owners can only release
    /// or quarantine them. Actual materialization must obtain a separate lease.
    host_forecasts: HashMap<ReservationCohortKey, u64>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum DomainQuarantineKind {
    #[default]
    None,
    DeviceFailure,
    LedgerCorruption,
}

#[derive(Debug, Default)]
struct ScopedDomainAccount {
    pending_bytes: u64,
    committed_bytes: u64,
    unreclaimable_bytes: u64,
    /// Diagnostic-only attribution. The aggregate fields above remain the
    /// scope-local accounting authority; admission never branches on this map.
    by_placement: HashMap<RuntimeOwnerPlacement, PlacementDomainAccount>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PlacementDomainAccount {
    pending_bytes: u64,
    committed_bytes: u64,
    unreclaimable_bytes: u64,
}

/// A single physical forecast, with independent handles in each participating cohort.
///
/// This is the SystemMemory lease: activation opens it as Reserved; residency
/// consumes the same receipts into Committed. GPU weight buffers never use it.
#[derive(Debug)]
struct MappingEnvelope {
    _source: MappingEnvelopeSource,
    mapping_bytes: u64,
    pending_bytes: u64,
    // This is the ledger debit's provenance, not a lifetime or access check.
    charged_to: ReservationCohortKey,
    handles: HashMap<ReservationCohortKey, u32>,
    // Keep the converted charge alive if the first builder rolls back while
    // another activation still holds a forecast. Released outside accounts.
    binding: Option<PackWeightResidencyHandle>,
    generation: u64,
    owner_scope_id: Option<NativeExecutionScopeId>,
    owner_placement: RuntimeOwnerPlacement,
    receipt_owner: Option<RuntimeOwnerGuard>,
    receipt_resource: Option<RuntimeResourceGuard>,
    receipt_descriptor: Option<RuntimeResourceDescriptor>,
}

/// RAII handle for [`DeviceMemoryBrokerSet::open_mapping_envelope`]. Drop
/// refunds unused forecasts or releases a pin on a previous binding.
pub(crate) enum MappingEnvelopeHandle {
    Forecast(MappingForecast),
    Resident { _lease: PackWeightResidencyHandle },
}

pub(crate) struct MappingForecast {
    broker: Arc<DeviceMemoryBrokerSet>,
    domain: MemoryDomainKey,
    key: PackWeightMappingIdentity,
    cohort: ReservationCohortKey,
    generation: u64,
}

/// Exact mapping identity and size travel together. Retaining its owner keeps
/// the allocation address from being reused while a forecast is outstanding.
#[derive(Debug, Clone)]
pub(crate) struct MappingEnvelopeSource {
    identity: PackWeightMappingIdentity,
    bytes: u64,
    _mapping: Option<Arc<memmap2::Mmap>>,
}

impl MappingEnvelopeSource {
    pub(crate) fn from_open_mapping(mapping: Arc<memmap2::Mmap>) -> Self {
        Self {
            identity: PackWeightMappingIdentity::from_open_mmap(&mapping),
            bytes: mapping.len().try_into().unwrap_or(u64::MAX),
            _mapping: Some(mapping),
        }
    }

    pub(crate) const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[cfg(test)]
    pub(crate) fn for_test(identity: usize, bytes: u64) -> Self {
        Self {
            identity: PackWeightMappingIdentity::from_raw_for_test(identity),
            bytes,
            _mapping: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ReservationCohortKey {
    Explicit(MemoryReservationCohortId),
    Anonymous(u64),
}

/// One domain row submitted to the broker as part of an atomic candidate
/// admission. Callers obtain these rows by joining a backend quote's native
/// domain identifiers with a fresh backend memory observation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainReservationRequest {
    pub domain: MemoryDomainKey,
    pub snapshot: DeviceMemorySnapshot,
    pub peak_bytes: u64,
    pub retained_bytes: u64,
    /// Bytes that must fit in **live** free/observed capacity for this row.
    ///
    /// `None` (default) means the observed check uses [`Self::peak_bytes`] —
    /// ordinary anonymous allocations. `Some(0)` is for already-open reclaimable
    /// file-backed residency: the policy ledger still charges `peak_bytes` so
    /// concurrent distinct packs fail closed, but live free is not required to
    /// cover the mapping size again (clean file pages are reclaimable and often
    /// still counted as free by the host).
    pub observed_peak_bytes: Option<u64>,
    pub requires_reconciliation: bool,
    pub resource_id: String,
    pub(crate) cohort_id: Option<MemoryReservationCohortId>,
}

impl DomainReservationRequest {
    pub fn from_footprint(footprint: DomainFootprint, snapshot: DeviceMemorySnapshot) -> Self {
        Self {
            domain: footprint.domain,
            snapshot,
            peak_bytes: footprint.peak_bytes,
            retained_bytes: footprint.retained_bytes,
            observed_peak_bytes: None,
            requires_reconciliation: footprint.requires_reconciliation,
            resource_id: footprint.resource_ids.join("+"),
            cohort_id: None,
        }
    }

    /// Policy still charges [`Self::peak_bytes`]; live free is not required
    /// again because this mapping is already open and reclaimable.
    pub fn already_open_file_backed(mut self) -> Self {
        self.observed_peak_bytes = Some(0);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_cohort_id(mut self, cohort_id: Option<MemoryReservationCohortId>) -> Self {
        self.cohort_id = cohort_id;
        self
    }
}

/// Live post-allocation evidence used to turn a provisional reservation into
/// an owner-bound committed lease. The allocation owner must remain alive
/// until this method either commits or the caller tears it down; otherwise the
/// snapshot and physical delta no longer describe the candidate being judged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DomainMemoryReconciliation {
    pub domain: MemoryDomainKey,
    pub actual_peak_bytes: u64,
    pub actual_retained_bytes: u64,
    pub snapshot_after: DeviceMemorySnapshot,
}

/// One process-wide ledger, internally partitioned by physical memory domain.
/// Clone/pass it as an `Arc`; do not instantiate one per request in a server.
#[derive(Debug)]
pub struct DeviceMemoryBrokerSet {
    policy: DeviceMemoryPolicy,
    accounts: Mutex<HashMap<MemoryDomainKey, DomainAccount>>,
    next_anonymous_cohort: AtomicU64,
    /// Shared FILE_BACKED pack-weight charges keyed by open mapping identity.
    /// See [`super::pack_weight_residency`].
    pub(crate) pack_weight_residencies: Mutex<PackWeightResidencies>,
    /// Monotonic generation for pack-weight residency entries (ABA guard).
    pub(crate) next_pack_weight_residency_generation: AtomicU64,
    next_mapping_envelope_generation: AtomicU64,
}

impl DeviceMemoryBrokerSet {
    pub fn new(policy: DeviceMemoryPolicy) -> Self {
        Self {
            policy,
            accounts: Mutex::new(HashMap::new()),
            next_anonymous_cohort: AtomicU64::new(1),
            pack_weight_residencies:
                super::pack_weight_residency::empty_pack_weight_residency_table(),
            next_pack_weight_residency_generation:
                super::pack_weight_residency::new_pack_weight_residency_generation_counter(),
            next_mapping_envelope_generation: AtomicU64::new(1),
        }
    }

    /// Open a SystemMemory forecast for one already-open pack mapping.
    ///
    /// This is its own lease: policy still charges `bytes` so two distinct
    /// packs fail closed, but live free is not required again because the
    /// mapping is already open and reclaimable. Ordinary
    /// [`Self::try_reserve_batch`] paths never see this object. Consume the
    /// lease through [`Self::try_consume_mapping_envelope`] when residency
    /// binds.
    pub(crate) fn open_mapping_envelope(
        self: &Arc<Self>,
        snapshot: DeviceMemorySnapshot,
        source: MappingEnvelopeSource,
        cohort_id: MemoryReservationCohortId,
        resource_id: String,
        owner_scope_id: Option<NativeExecutionScopeId>,
        owner_placement: RuntimeOwnerPlacement,
    ) -> Result<MappingEnvelopeHandle, MemoryPlanningError> {
        let bytes = source.bytes;
        if bytes == 0 || resource_id.trim().is_empty() {
            return Err(MemoryPlanningError::EmptyResourceId);
        }
        let owner_placement = if owner_scope_id.is_some() {
            owner_placement
        } else {
            RuntimeOwnerPlacement::Unknown
        };
        let domain = MemoryDomainKey::SystemMemory;
        let cohort = ReservationCohortKey::Explicit(cohort_id);
        let key = source.identity;
        if snapshot.confidence == MemoryObservationConfidence::Unknown {
            return Err(MemoryPlanningError::MemoryObservationUnavailable {
                domain: domain.clone(),
                resource_id,
            });
        }
        let snapshot = snapshot.normalized()?;
        let (policy_ceiling, observed_ceiling) = self.policy.limits(snapshot)?;
        // A later file can activate a mapping still held by an idle session.
        // Pin the exact committed lease, never a filename or content match.
        // Hold the residency lock through forecast lookup to serialize with binding.
        let mut table = self
            .pack_weight_residencies
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let resident = join_pack_weight_residency(
            &mut table,
            &PackWeightResidencyKey {
                domain: domain.clone(),
                mapping_identity: source.identity,
            },
            bytes,
        )?;
        if resident.is_some() {
            // On a validation error the pin may be the last owner.
            drop(table);
        }
        let mut accounts = self.lock_accounts();
        let empty_account = DomainAccount::default();
        let account = accounts.get(&domain).unwrap_or(&empty_account);
        if account.quarantined {
            return Err(MemoryPlanningError::DeviceQuarantined {
                domain: domain.clone(),
            });
        }
        if !domain_account_is_consistent(account) {
            mark_ledger_corruption(accounts.entry(domain.clone()).or_default());
            return Err(MemoryPlanningError::ReservationLedgerCorrupted {
                domain: domain.clone(),
            });
        }
        if let Some(lease) = resident {
            drop(accounts);
            lease.record_receipt_reuse();
            return Ok(MappingEnvelopeHandle::Resident { _lease: lease });
        }
        let existing = account
            .mapping_envelopes
            .get(&key)
            .map(|envelope| (envelope.mapping_bytes, envelope.generation));
        if let Some((mapping_bytes, generation)) = existing {
            if mapping_bytes != bytes {
                return Err(MemoryPlanningError::ReservationLedgerCorrupted { domain });
            }
            let account = accounts.entry(domain.clone()).or_default();
            let envelope = account.mapping_envelopes.get_mut(&key).ok_or(
                MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: domain.clone(),
                },
            )?;
            let count = envelope.handles.entry(cohort).or_default();
            *count = count
                .checked_add(1)
                .ok_or(MemoryPlanningError::ArithmeticOverflow {
                    operation: "mapping envelope handle count",
                })?;
            drop(accounts);
            return Ok(MappingEnvelopeHandle::Forecast(MappingForecast {
                broker: Arc::clone(self),
                domain,
                key,
                cohort,
                generation,
            }));
        }
        if account
            .exclusive_pending_cohort
            .is_some_and(|exclusive| exclusive != cohort)
        {
            return Err(MemoryPlanningError::DeviceDomainBusy {
                domain: domain.clone(),
                resource_id,
                pending_bytes: account.pending_bytes,
                exclusive_pending_children: account.exclusive_pending_children,
            });
        }
        // A new mapping is an additional forecast even inside this cohort.
        // Only reopening the exact mapping above can share an existing hold.
        let occupied = account
            .committed_bytes
            .checked_add(account.unreclaimable_bytes)
            .and_then(|bytes| bytes.checked_add(account.pending_bytes))
            .ok_or(MemoryPlanningError::ReservationLedgerCorrupted {
                domain: domain.clone(),
            })?;
        let policy_remaining = policy_ceiling.saturating_sub(occupied);
        // Observed peak is zero: the mapping is already open. Policy still
        // charges `bytes` so concurrent distinct packs fail closed.
        if bytes > policy_remaining {
            return Err(MemoryPlanningError::DeviceBudgetExceeded {
                domain: domain.clone(),
                resource_id,
                requested_bytes: bytes,
                pending_bytes: account.pending_bytes,
                committed_bytes: account.committed_bytes,
                unreclaimable_bytes: account.unreclaimable_bytes,
                policy_ceiling,
                observed_ceiling,
                available_bytes: policy_remaining,
            });
        }
        let generation = self
            .next_mapping_envelope_generation
            .fetch_add(1, Ordering::Relaxed);
        let _ = resource_id;
        let account = accounts.entry(domain.clone()).or_default();
        charge_pending_bytes(
            account,
            &domain,
            cohort,
            bytes,
            0,
            owner_scope_id,
            owner_placement,
        )?;
        account.mapping_envelopes.insert(
            key,
            MappingEnvelope {
                _source: source,
                mapping_bytes: bytes,
                pending_bytes: bytes,
                charged_to: cohort,
                handles: HashMap::from([(cohort, 1)]),
                binding: None,
                generation,
                owner_scope_id,
                owner_placement,
                receipt_owner: None,
                receipt_resource: None,
                receipt_descriptor: None,
            },
        );
        drop(accounts);
        Ok(MappingEnvelopeHandle::Forecast(MappingForecast {
            broker: Arc::clone(self),
            domain,
            key,
            cohort,
            generation,
        }))
    }

    /// Attach the live Reserved receipt to an open mapping envelope.
    pub(crate) fn attach_mapping_envelope_receipt(
        &self,
        handle: &MappingEnvelopeHandle,
        collector: RuntimeReceiptCollector,
        mut owner_descriptor: RuntimeOwnerDescriptor,
        resource: RuntimeResourceDescriptor,
    ) {
        let MappingEnvelopeHandle::Forecast(handle) = handle else {
            // The shared binding already owns the sole resource receipt.
            return;
        };
        if handle.generation == 0 || !collector.is_available() {
            return;
        }
        let mut accounts = self.lock_accounts();
        let Some(account) = accounts.get_mut(&handle.domain) else {
            return;
        };
        let Some(envelope) = account.mapping_envelopes.get_mut(&handle.key) else {
            return;
        };
        if envelope.generation != handle.generation
            || envelope.pending_bytes == 0
            || envelope.receipt_owner.is_some()
            || envelope
                .owner_scope_id
                .is_some_and(|id| id != collector.scope_id())
        {
            return;
        }
        owner_descriptor.placement = envelope.owner_placement;
        let owner = collector.start_owner(
            owner_descriptor,
            crate::models::native_execution_services::current_execution_cache_attempt_id(),
        );
        let Some(owner_id) = owner.owner_id() else {
            return;
        };
        let mut descriptor = resource;
        descriptor.placement = envelope.owner_placement;
        envelope.receipt_resource = collector.acquire_resource(owner_id, descriptor.clone());
        envelope.receipt_descriptor = envelope.receipt_resource.as_ref().map(|_| descriptor);
        envelope.receipt_owner = Some(owner);
    }

    /// Called under the residency lock. Only outstanding forecasts need a pin;
    /// a concurrent final forecast drop may already have removed the envelope.
    pub(super) fn pin_converted_mapping(
        &self,
        mapping: PackWeightMappingIdentity,
        lease: &PackWeightResidencyHandle,
    ) {
        if let Some(envelope) = self
            .lock_accounts()
            .get_mut(&MemoryDomainKey::SystemMemory)
            .and_then(|account| account.mapping_envelopes.get_mut(&mapping))
            && envelope.pending_bytes == 0
            && envelope.binding.is_none()
        {
            envelope.binding = Some(lease.clone());
        }
    }

    /// Consume the exact mapping of a participating cohort, debiting the
    /// original ledger row even if its activation has already rolled back.
    ///
    /// Returns `Ok(None)` when no covering envelope exists; the caller then
    /// reserves normally. GPU weight buffers must not call this.
    pub(crate) fn try_consume_mapping_envelope(
        self: &Arc<Self>,
        mapping: PackWeightMappingIdentity,
        bytes: u64,
        cohort_id: Option<MemoryReservationCohortId>,
        resource_id: String,
    ) -> Result<Option<DeviceMemoryReservationBatch>, MemoryPlanningError> {
        let Some(cohort_id) = cohort_id else {
            return Ok(None);
        };
        if bytes == 0 {
            return Err(MemoryPlanningError::EmptyResourceId);
        }
        let domain = MemoryDomainKey::SystemMemory;
        let cohort = ReservationCohortKey::Explicit(cohort_id);
        let key = mapping;
        let mut accounts = self.lock_accounts();
        let Some(account) = accounts.get_mut(&domain) else {
            return Ok(None);
        };
        let (cohort, owner_scope_id, owner_placement) = {
            let Some(envelope) = account.mapping_envelopes.get_mut(&key) else {
                return Ok(None);
            };
            if envelope.mapping_bytes != bytes {
                return Err(MemoryPlanningError::ReservationLedgerCorrupted { domain });
            }
            if envelope.pending_bytes < bytes || !envelope.handles.contains_key(&cohort) {
                return Ok(None);
            }
            envelope.pending_bytes -= bytes;
            (
                envelope.charged_to,
                envelope.owner_scope_id,
                envelope.owner_placement,
            )
        };
        let donor = ReservationEntry {
            domain: domain.clone(),
            resource_id: resource_id.clone(),
            reserved_peak_bytes: bytes,
            ledger_charge_bytes: bytes,
            observed_ledger_charge_bytes: 0,
            quoted_retained_bytes: bytes,
            committed_bytes: 0,
            requires_reconciliation: false,
            holds_exclusive_gate: false,
            host_forecast: false,
            cohort,
            owner_scope_id,
            owner_placement,
            quarantine_bytes: bytes,
            receipt_resource: None,
            receipt_descriptor: None,
        };
        release_pending_bytes(account, &donor);
        account.committed_bytes = account.committed_bytes.checked_add(bytes).ok_or(
            MemoryPlanningError::ArithmeticOverflow {
                operation: "mapping envelope consume",
            },
        )?;
        add_scoped_committed_bytes(account, &donor, bytes);
        let (receipt_resource, receipt_descriptor, receipt_owner) =
            match account.mapping_envelopes.get_mut(&key) {
                Some(envelope) => (
                    envelope.receipt_resource.take(),
                    envelope.receipt_descriptor.take(),
                    envelope.receipt_owner.take(),
                ),
                None => (None, None, None),
            };
        drop(accounts);
        let mut consumed = donor;
        consumed.committed_bytes = bytes;
        consumed.ledger_charge_bytes = 0;
        consumed.receipt_resource = receipt_resource;
        consumed.receipt_descriptor = receipt_descriptor;
        if let Some(resource) = consumed.receipt_resource.as_ref() {
            if let Some(mut descriptor) = consumed.receipt_descriptor.clone() {
                descriptor.peak = RuntimeReceiptMetric::Known(bytes);
                descriptor.requested = RuntimeReceiptMetric::Known(bytes);
                descriptor.retained = RuntimeReceiptMetric::Known(bytes);
                resource.update_descriptor(descriptor.clone());
                consumed.receipt_descriptor = Some(descriptor);
            }
            resource.set_state(RuntimeResourceState::Committed);
        }
        Ok(Some(DeviceMemoryReservationBatch {
            broker: Arc::clone(self),
            entries: vec![consumed],
            state: ReservationState::Committed,
            receipt_owner,
        }))
    }

    /// Absolute bytes deliberately left outside OpenASR ownership in every
    /// physical domain. Native providers use this policy reserve for opaque
    /// command-buffer/driver commitments that cannot be attributed to an
    /// engine-visible allocation claim.
    pub fn minimum_headroom_bytes(&self) -> u64 {
        self.policy.minimum_headroom_bytes
    }

    /// Atomically reserves every physical domain used by one candidate.
    ///
    /// A discrete-GPU candidate often has both device-local and system-memory
    /// rows. Checking them one by one would permit another session to consume
    /// the second domain after the first had passed, creating a partial
    /// admission and a classic check-then-act race. This method validates all
    /// rows under one process-wide lock and mutates none unless all fit.
    pub fn try_reserve_batch(
        self: &Arc<Self>,
        requests: Vec<DomainReservationRequest>,
    ) -> Result<DeviceMemoryReservationBatch, MemoryPlanningError> {
        self.try_reserve_batch_for_scope_and_placement(
            requests,
            crate::models::native_execution_services::current_native_execution_scope_id(),
            RuntimeOwnerPlacement::Unknown,
        )
    }

    /// Scoped admission with a diagnostic ownership attribution captured
    /// before any allocation. The placement never changes physical capacity
    /// policy; it only makes later receipt reconciliation lane-exact.
    pub(crate) fn try_reserve_batch_for_scope_and_placement(
        self: &Arc<Self>,
        requests: Vec<DomainReservationRequest>,
        owner_scope_id: Option<NativeExecutionScopeId>,
        owner_placement: RuntimeOwnerPlacement,
    ) -> Result<DeviceMemoryReservationBatch, MemoryPlanningError> {
        self.try_reserve_partitioned_for_scope_and_placements(
            vec![requests],
            owner_scope_id,
            vec![owner_placement],
        )?
        .pop()
        .ok_or(MemoryPlanningError::ReservationLedgerCorrupted {
            domain: MemoryDomainKey::SystemMemory,
        })
    }

    /// Atomically admits one candidate while preserving separate native-owner
    /// leases. Each partition becomes one child batch, but capacity is checked
    /// against the sum of every partition under the same ledger lock.
    ///
    /// If any child in a physical domain is provisional, that domain must have
    /// no pre-existing pending allocation and is made candidate-exclusive until
    /// every child touching the domain commits, quarantines, or releases. This
    /// is the concurrency proof that permits a reconciled physical delta to be
    /// larger than a provider's non-upper-bound estimate.
    pub fn try_reserve_partitioned(
        self: &Arc<Self>,
        partitions: Vec<Vec<DomainReservationRequest>>,
    ) -> Result<Vec<DeviceMemoryReservationBatch>, MemoryPlanningError> {
        let placements = vec![RuntimeOwnerPlacement::Unknown; partitions.len()];
        self.try_reserve_partitioned_for_scope_and_placements(
            partitions,
            crate::models::native_execution_services::current_native_execution_scope_id(),
            placements,
        )
    }

    pub(crate) fn try_reserve_partitioned_for_scope_and_placements(
        self: &Arc<Self>,
        partitions: Vec<Vec<DomainReservationRequest>>,
        owner_scope_id: Option<NativeExecutionScopeId>,
        owner_placements: Vec<RuntimeOwnerPlacement>,
    ) -> Result<Vec<DeviceMemoryReservationBatch>, MemoryPlanningError> {
        if owner_placements.len() != partitions.len() {
            return Err(MemoryPlanningError::ReservationPlacementSetMismatch {
                expected: partitions.len(),
                actual: owner_placements.len(),
            });
        }
        if owner_scope_id.is_none()
            && owner_placements
                .iter()
                .any(|placement| !matches!(placement, RuntimeOwnerPlacement::Unknown))
        {
            return Err(MemoryPlanningError::ReservationPlacementWithoutScope);
        }

        #[derive(Clone)]
        struct Aggregate {
            snapshot: DeviceMemorySnapshot,
            peak_bytes: u64,
            /// Live free/observed capacity required for this aggregate. Defaults
            /// to [`Self::peak_bytes`] per row unless a request overrides with
            /// [`DomainReservationRequest::observed_peak_bytes`] (e.g. already-
            /// open reclaimable file-backed residency uses 0).
            observed_peak_bytes: u64,
            retained_bytes: u64,
            requires_reconciliation: bool,
            resource_ids: Vec<String>,
            child_count: u32,
        }

        let mut explicit_cohort = None;
        let mut saw_unscoped_request = false;
        for request in partitions.iter().flatten() {
            match request.cohort_id {
                Some(cohort) => match explicit_cohort {
                    Some(existing) if existing != cohort => {
                        return Err(MemoryPlanningError::MixedReservationCohorts);
                    }
                    None => explicit_cohort = Some(cohort),
                    Some(_) => {}
                },
                None => saw_unscoped_request = true,
            }
        }
        if explicit_cohort.is_some() && saw_unscoped_request {
            return Err(MemoryPlanningError::MixedReservationCohorts);
        }
        let cohort = explicit_cohort.map_or_else(
            || {
                ReservationCohortKey::Anonymous(
                    self.next_anonymous_cohort.fetch_add(1, Ordering::Relaxed),
                )
            },
            ReservationCohortKey::Explicit,
        );

        let mut aggregates = BTreeMap::<MemoryDomainKey, Aggregate>::new();
        for partition in &partitions {
            let mut seen_domains = HashSet::with_capacity(partition.len());
            for request in partition {
                if request.resource_id.trim().is_empty() {
                    return Err(MemoryPlanningError::EmptyResourceId);
                }
                if request.retained_bytes > request.peak_bytes {
                    return Err(MemoryPlanningError::InvalidDomainFootprint {
                        domain: request.domain.clone(),
                        peak_bytes: request.peak_bytes,
                        retained_bytes: request.retained_bytes,
                    });
                }
                let row_observed_peak = request.observed_peak_bytes.unwrap_or(request.peak_bytes);
                if row_observed_peak > request.peak_bytes {
                    return Err(MemoryPlanningError::InvalidDomainFootprint {
                        domain: request.domain.clone(),
                        peak_bytes: request.peak_bytes,
                        retained_bytes: row_observed_peak,
                    });
                }
                if !seen_domains.insert(request.domain.clone()) {
                    return Err(MemoryPlanningError::DuplicateMemoryDomain {
                        domain: request.domain.clone(),
                    });
                }
                if request.snapshot.confidence == MemoryObservationConfidence::Unknown {
                    return Err(MemoryPlanningError::MemoryObservationUnavailable {
                        domain: request.domain.clone(),
                        resource_id: request.resource_id.clone(),
                    });
                }
                let normalized = request.snapshot.normalized()?;
                if let Some(aggregate) = aggregates.get_mut(&request.domain) {
                    aggregate.snapshot = merge_candidate_snapshots(aggregate.snapshot, normalized);
                    aggregate.peak_bytes = aggregate
                        .peak_bytes
                        .checked_add(request.peak_bytes)
                        .ok_or(MemoryPlanningError::ArithmeticOverflow {
                            operation: "partitioned candidate peak sum",
                        })?;
                    aggregate.observed_peak_bytes = aggregate
                        .observed_peak_bytes
                        .checked_add(row_observed_peak)
                        .ok_or(MemoryPlanningError::ArithmeticOverflow {
                            operation: "partitioned candidate observed peak sum",
                        })?;
                    aggregate.retained_bytes = aggregate
                        .retained_bytes
                        .checked_add(request.retained_bytes)
                        .ok_or(MemoryPlanningError::ArithmeticOverflow {
                            operation: "partitioned candidate retained sum",
                        })?;
                    aggregate.requires_reconciliation |= request.requires_reconciliation;
                    aggregate.resource_ids.push(request.resource_id.clone());
                    aggregate.child_count = aggregate.child_count.checked_add(1).ok_or(
                        MemoryPlanningError::ArithmeticOverflow {
                            operation: "exclusive child count",
                        },
                    )?;
                } else {
                    aggregates.insert(
                        request.domain.clone(),
                        Aggregate {
                            snapshot: normalized,
                            peak_bytes: request.peak_bytes,
                            observed_peak_bytes: row_observed_peak,
                            retained_bytes: request.retained_bytes,
                            requires_reconciliation: request.requires_reconciliation,
                            resource_ids: vec![request.resource_id.clone()],
                            child_count: 1,
                        },
                    );
                }
            }
        }

        // Keep diagnostic placement sums separate from physical-domain
        // aggregates. The latter remain the only values used for admission.
        let mut placement_peaks = HashMap::<(MemoryDomainKey, RuntimeOwnerPlacement), u64>::new();
        for (partition, placement) in partitions.iter().zip(owner_placements.iter().copied()) {
            for request in partition {
                let slot = placement_peaks
                    .entry((request.domain.clone(), placement))
                    .or_default();
                *slot = slot.checked_add(request.peak_bytes).ok_or(
                    MemoryPlanningError::ArithmeticOverflow {
                        operation: "scoped placement pending reservation sum",
                    },
                )?;
            }
        }

        let mut accounts = self.lock_accounts();
        let empty_account = DomainAccount::default();
        // Read-only validation first: no account is mutated unless the complete
        // multi-owner candidate fits every physical domain.
        for (domain, aggregate) in &aggregates {
            let (policy_ceiling, observed_ceiling) = self.policy.limits(aggregate.snapshot)?;
            let quarantined = accounts
                .get(domain)
                .is_some_and(|account| account.quarantined);
            if quarantined
                && !try_recover_dedicated_device_failure(
                    accounts.entry(domain.clone()).or_default(),
                    domain,
                    aggregate.snapshot,
                )
            {
                return Err(MemoryPlanningError::DeviceQuarantined {
                    domain: domain.clone(),
                });
            }
            let account = accounts.get(domain).unwrap_or(&empty_account);
            if !domain_account_is_consistent(account) {
                mark_ledger_corruption(accounts.entry(domain.clone()).or_default());
                return Err(MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: domain.clone(),
                });
            }
            let same_cohort_pending = account
                .pending_bytes_by_cohort
                .get(&cohort)
                .copied()
                .unwrap_or(0);
            let mut other_cohort_pending =
                account
                    .pending_bytes
                    .checked_sub(same_cohort_pending)
                    .ok_or_else(|| MemoryPlanningError::ReservationLedgerCorrupted {
                        domain: domain.clone(),
                    })?;
            if aggregate.requires_reconciliation && *domain == MemoryDomainKey::SystemMemory {
                // A verified mmap already exists, and a declared-host forecast
                // cannot allocate. Counting either as an in-flight allocation
                // makes two activations wait for each other's teardown before
                // either can construct its first owner. Keep every byte charged
                // to policy and observations, including during reconciliation.
                other_cohort_pending = account
                    .mapping_envelopes
                    .values()
                    .filter(|envelope| envelope.charged_to != cohort)
                    .map(|envelope| envelope.pending_bytes)
                    .chain(
                        account
                            .host_forecasts
                            .iter()
                            .filter(|(key, _)| **key != cohort)
                            .map(|(_, bytes)| *bytes),
                    )
                    .try_fold(other_cohort_pending, u64::checked_sub)
                    .ok_or_else(|| MemoryPlanningError::ReservationLedgerCorrupted {
                        domain: domain.clone(),
                    })?;
            }
            if account
                .exclusive_pending_cohort
                .is_some_and(|exclusive| exclusive != cohort)
                || (aggregate.requires_reconciliation && other_cohort_pending != 0)
            {
                return Err(MemoryPlanningError::DeviceDomainBusy {
                    domain: domain.clone(),
                    resource_id: aggregate.resource_ids.join("+"),
                    pending_bytes: account.pending_bytes,
                    exclusive_pending_children: account.exclusive_pending_children,
                });
            }
            let occupied = policy_occupied_bytes(account, cohort, 0).ok_or(
                MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: domain.clone(),
                },
            )?;
            let policy_remaining = policy_ceiling.saturating_sub(occupied);
            // Pending reservations are not necessarily reflected in the
            // driver's free snapshot yet. Committed allocations normally are,
            // so subtracting committed bytes here would count them twice.
            //
            // Policy occupancy charges committed bytes, this cohort's
            // observed-pending (anonymous host/graph), and every other
            // cohort's pending. Same-cohort file-backed mapping holds
            // (observed=0) stay on the policy ledger so a *different* pack
            // fails closed, but they must not crowd out this candidate's
            // later encoder metadata, prepared-runtime counters, or graph
            // buffers. Observed remaining subtracts only observed-pending.
            let policy_ok = aggregate.peak_bytes <= policy_remaining;
            let observed_remaining =
                observed_ceiling.saturating_sub(account.observed_pending_bytes);
            let observed_ok = aggregate.observed_peak_bytes <= observed_remaining;
            if !policy_ok || !observed_ok {
                let available_bytes = if !policy_ok {
                    policy_remaining
                } else {
                    observed_remaining
                };
                return Err(MemoryPlanningError::DeviceBudgetExceeded {
                    domain: domain.clone(),
                    resource_id: aggregate.resource_ids.join("+"),
                    requested_bytes: aggregate.peak_bytes,
                    pending_bytes: account.pending_bytes,
                    committed_bytes: account.committed_bytes,
                    unreclaimable_bytes: account.unreclaimable_bytes,
                    policy_ceiling,
                    observed_ceiling,
                    available_bytes,
                });
            }
            account
                .pending_bytes
                .checked_add(aggregate.peak_bytes)
                .ok_or(MemoryPlanningError::ArithmeticOverflow {
                    operation: "pending reservation sum",
                })?;
            if let Some(owner_scope_id) = owner_scope_id {
                let scoped = account.by_scope.get(&owner_scope_id);
                scoped
                    .map(|account| account.pending_bytes)
                    .unwrap_or(0)
                    .checked_add(aggregate.peak_bytes)
                    .ok_or(MemoryPlanningError::ArithmeticOverflow {
                        operation: "scoped pending reservation sum",
                    })?;
                for ((placement_domain, placement), bytes) in &placement_peaks {
                    if placement_domain != domain {
                        continue;
                    }
                    scoped
                        .and_then(|account| account.by_placement.get(placement))
                        .map(|account| account.pending_bytes)
                        .unwrap_or(0)
                        .checked_add(*bytes)
                        .ok_or(MemoryPlanningError::ArithmeticOverflow {
                            operation: "scoped placement pending reservation sum",
                        })?;
                }
            }
            if aggregate.requires_reconciliation {
                account
                    .exclusive_pending_children
                    .checked_add(aggregate.child_count)
                    .ok_or(MemoryPlanningError::ArithmeticOverflow {
                        operation: "exclusive pending child sum",
                    })?;
            }
        }

        let mut remaining_incremental = BTreeMap::<MemoryDomainKey, u64>::new();
        let mut remaining_observed_incremental = BTreeMap::<MemoryDomainKey, u64>::new();
        for (domain, aggregate) in &aggregates {
            let account = accounts.entry(domain.clone()).or_default();
            remaining_incremental.insert(domain.clone(), aggregate.peak_bytes);
            remaining_observed_incremental.insert(domain.clone(), aggregate.observed_peak_bytes);
            account.pending_bytes += aggregate.peak_bytes;
            account.observed_pending_bytes = account
                .observed_pending_bytes
                .checked_add(aggregate.observed_peak_bytes)
                .ok_or(MemoryPlanningError::ArithmeticOverflow {
                    operation: "observed pending reservation sum",
                })?;
            if aggregate.observed_peak_bytes > 0 {
                *account
                    .observed_pending_bytes_by_cohort
                    .entry(cohort)
                    .or_default() += aggregate.observed_peak_bytes;
            }
            if let Some(owner_scope_id) = owner_scope_id {
                account
                    .by_scope
                    .entry(owner_scope_id)
                    .or_default()
                    .pending_bytes += aggregate.peak_bytes;
            }
            *account.pending_bytes_by_cohort.entry(cohort).or_default() += aggregate.peak_bytes;
            if aggregate.requires_reconciliation {
                debug_assert!(
                    account
                        .exclusive_pending_cohort
                        .is_none_or(|exclusive| exclusive == cohort)
                );
                account.exclusive_pending_cohort = Some(cohort);
                account.exclusive_pending_children += aggregate.child_count;
            }
        }

        let mut batches = Vec::with_capacity(partitions.len());
        for (partition, owner_placement) in partitions.into_iter().zip(owner_placements) {
            let mut entries = Vec::with_capacity(partition.len());
            for request in partition {
                let holds_exclusive_gate = aggregates
                    .get(&request.domain)
                    .expect("partition domains were aggregated above")
                    .requires_reconciliation;
                let leftover = remaining_incremental
                    .get_mut(&request.domain)
                    .expect("partition domains were aggregated above");
                let ledger_charge_bytes = request.peak_bytes.min(*leftover);
                *leftover -= ledger_charge_bytes;
                let leftover_observed = remaining_observed_incremental
                    .get_mut(&request.domain)
                    .expect("partition domains were aggregated above");
                let observed_ledger_charge_bytes = request
                    .observed_peak_bytes
                    .unwrap_or(request.peak_bytes)
                    .min(*leftover_observed);
                *leftover_observed -= observed_ledger_charge_bytes;
                if let Some(owner_scope_id) = owner_scope_id {
                    let scoped = accounts
                        .entry(request.domain.clone())
                        .or_default()
                        .by_scope
                        .entry(owner_scope_id)
                        .or_default();
                    scoped
                        .by_placement
                        .entry(owner_placement)
                        .or_default()
                        .pending_bytes += ledger_charge_bytes;
                }
                entries.push(ReservationEntry {
                    domain: request.domain,
                    resource_id: request.resource_id,
                    reserved_peak_bytes: request.peak_bytes,
                    ledger_charge_bytes,
                    observed_ledger_charge_bytes,
                    quoted_retained_bytes: request.retained_bytes,
                    committed_bytes: 0,
                    requires_reconciliation: request.requires_reconciliation,
                    holds_exclusive_gate,
                    host_forecast: false,
                    cohort,
                    owner_scope_id,
                    owner_placement,
                    quarantine_bytes: request.peak_bytes,
                    receipt_resource: None,
                    receipt_descriptor: None,
                });
            }
            let state = if entries.is_empty() {
                ReservationState::Released
            } else {
                ReservationState::Pending
            };
            batches.push(DeviceMemoryReservationBatch {
                broker: Arc::clone(self),
                entries,
                state,
                receipt_owner: None,
            });
        }
        drop(accounts);
        Ok(batches)
    }

    /// Current committed bytes on dedicated heaps in this broker. Excludes
    /// system/UMA memory, pending plans and allocations outside the broker.
    /// This is not a physical VRAM counter.
    pub fn committed_dedicated_bytes(&self) -> u64 {
        self.lock_accounts()
            .iter()
            .filter(|(domain, _)| matches!(domain, MemoryDomainKey::DedicatedDevice { .. }))
            .fold(0u64, |sum, (_, account)| {
                sum.saturating_add(account.committed_bytes)
            })
    }

    pub fn usage(&self, domain: &MemoryDomainKey) -> DeviceMemoryUsage {
        let accounts = self.lock_accounts();
        let Some(account) = accounts.get(domain) else {
            return DeviceMemoryUsage::default();
        };
        DeviceMemoryUsage {
            pending_bytes: account.pending_bytes,
            committed_bytes: account.committed_bytes,
            unreclaimable_bytes: account.unreclaimable_bytes,
            exclusive_pending: account.exclusive_pending_children != 0,
            quarantined: account.quarantined,
        }
    }

    #[cfg(test)]
    pub(crate) fn observed_pending_bytes(&self, domain: &MemoryDomainKey) -> u64 {
        self.lock_accounts()
            .get(domain)
            .map(|account| account.observed_pending_bytes)
            .unwrap_or(0)
    }

    /// Diagnostic snapshot of every physical-domain ledger row. Receipts
    /// compare against this map; admission never reads it.
    #[allow(dead_code)]
    pub(crate) fn ledger_snapshot(&self) -> BTreeMap<MemoryDomainKey, DeviceMemoryUsage> {
        self.lock_accounts()
            .iter()
            .map(|(domain, account)| {
                (
                    domain.clone(),
                    DeviceMemoryUsage {
                        pending_bytes: account.pending_bytes,
                        committed_bytes: account.committed_bytes,
                        unreclaimable_bytes: account.unreclaimable_bytes,
                        exclusive_pending: account.exclusive_pending_children != 0,
                        quarantined: account.quarantined,
                    },
                )
            })
            .collect()
    }

    /// Diagnostic rows for one service root, split by the placement captured
    /// before admission. Receipt attestation uses this projection so equal
    /// byte totals in two execution lanes cannot cancel each other out.
    pub(crate) fn ledger_snapshot_for_scope_by_placement(
        &self,
        scope_id: NativeExecutionScopeId,
    ) -> HashMap<(MemoryDomainKey, RuntimeOwnerPlacement), DeviceMemoryUsage> {
        let accounts = self.lock_accounts();
        let mut rows = HashMap::new();
        for (domain, account) in accounts.iter() {
            let Some(scoped) = account.by_scope.get(&scope_id) else {
                continue;
            };
            for (placement, attributed) in &scoped.by_placement {
                rows.insert(
                    (domain.clone(), *placement),
                    DeviceMemoryUsage {
                        pending_bytes: attributed.pending_bytes,
                        committed_bytes: attributed.committed_bytes,
                        unreclaimable_bytes: attributed.unreclaimable_bytes,
                        exclusive_pending: account.exclusive_pending_children != 0,
                        quarantined: account.quarantined,
                    },
                );
            }
        }
        rows
    }

    fn lock_accounts(&self) -> MutexGuard<'_, HashMap<MemoryDomainKey, DomainAccount>> {
        self.accounts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceMemoryUsage {
    pub pending_bytes: u64,
    pub committed_bytes: u64,
    pub unreclaimable_bytes: u64,
    pub exclusive_pending: bool,
    pub quarantined: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReservationState {
    Pending,
    Committed,
    Quarantined,
    Released,
}

/// RAII ownership of an admitted allocation. Commit only after the native
/// allocation succeeds; keep the committed value inside the actual native
/// buffer/runtime owner so logical cache eviction cannot refund bytes before
/// the buffer's `Drop` really runs.
#[derive(Debug)]
struct ReservationEntry {
    domain: MemoryDomainKey,
    resource_id: String,
    reserved_peak_bytes: u64,
    /// Bytes this child actually added to the domain ledger. For partitioned
    /// admission this is the child's share of the domain aggregate.
    ledger_charge_bytes: u64,
    /// Share of [`Self::ledger_charge_bytes`] that still requires live
    /// free/observed capacity. Zero for already-open file-backed mappings.
    observed_ledger_charge_bytes: u64,
    quoted_retained_bytes: u64,
    committed_bytes: u64,
    requires_reconciliation: bool,
    holds_exclusive_gate: bool,
    host_forecast: bool,
    cohort: ReservationCohortKey,
    owner_scope_id: Option<NativeExecutionScopeId>,
    /// Diagnostic attribution captured at admission. It never affects the
    /// physical-domain capacity decision.
    owner_placement: RuntimeOwnerPlacement,
    /// Conservative charge if native state becomes unreclaimable before the
    /// transaction can commit. Reconciliation evidence may raise this above
    /// the provider's provisional estimate.
    quarantine_bytes: u64,
    /// Diagnostic-only native ownership context. It mirrors this entry's
    /// lifecycle but never participates in admission or accounting.
    receipt_resource: Option<RuntimeResourceGuard>,
    receipt_descriptor: Option<RuntimeResourceDescriptor>,
}

/// RAII ownership for all physical domains retained by one concrete runtime
/// owner (weight cache, session arena, or runner high-water allocation).
#[derive(Debug)]
pub struct DeviceMemoryReservationBatch {
    broker: Arc<DeviceMemoryBrokerSet>,
    entries: Vec<ReservationEntry>,
    state: ReservationState,
    /// Diagnostic-only owner context. Declared after entries so resource guards
    /// drop before their owner guard and cannot leave dangling receipt rows.
    receipt_owner: Option<crate::models::runtime_receipts::RuntimeOwnerGuard>,
}

/// A capacity forecast cannot be committed as an allocation. Only the actual
/// host owner can acquire a materialization lease and reconcile its allocation.
pub(crate) struct HostActivationForecast(DeviceMemoryReservationBatch);

impl HostActivationForecast {
    pub(crate) fn new(mut batch: DeviceMemoryReservationBatch) -> Result<Self, String> {
        let [entry] = batch.entries.as_mut_slice() else {
            return Err("host activation must quote one physical domain".to_owned());
        };
        if batch.state != ReservationState::Pending
            || entry.domain != MemoryDomainKey::SystemMemory
            || entry.ledger_charge_bytes == 0
        {
            return Err("expected a pending host activation reservation".to_owned());
        }
        // Never transfer or bypass the gate of a provisional backend quote.
        if !entry.holds_exclusive_gate && !entry.requires_reconciliation {
            let mut accounts = batch.broker.lock_accounts();
            let account = accounts
                .get_mut(&entry.domain)
                .ok_or_else(|| "missing host activation account".to_owned())?;
            let current = account.host_forecasts.entry(entry.cohort).or_default();
            *current = current
                .checked_add(entry.ledger_charge_bytes)
                .ok_or_else(|| "host activation forecast overflow".to_owned())?;
            entry.host_forecast = true;
        }
        Ok(Self(batch))
    }

    pub(crate) fn quarantine(&mut self) {
        self.0.quarantine();
    }
}

impl DeviceMemoryReservationBatch {
    /// Attaches bounded receipt evidence to an already-admitted batch. This is
    /// deliberately post-admission and one-way: receipt allocation cannot
    /// reject, resize, or otherwise alter the broker ledger.
    pub(crate) fn attach_receipt(
        &mut self,
        collector: RuntimeReceiptCollector,
        mut owner_descriptor: RuntimeOwnerDescriptor,
        resources: Vec<(MemoryDomainKey, RuntimeResourceDescriptor)>,
    ) {
        if !collector.is_available() || self.entries.is_empty() {
            return;
        }
        let owner_placement = self.entries[0].owner_placement;
        if self
            .entries
            .iter()
            .any(|entry| entry.owner_placement != owner_placement)
        {
            return;
        }
        // The pre-admission attribution is authoritative. Caller-built
        // receipt metadata may add labels/evidence, but cannot rebind a lease.
        owner_descriptor.placement = owner_placement;
        let mut resources = resources.into_iter().collect::<HashMap<_, _>>();
        let owner = collector.start_owner(
            owner_descriptor,
            crate::models::native_execution_services::current_execution_cache_attempt_id(),
        );
        let Some(owner_id) = owner.owner_id() else {
            return;
        };
        for entry in &mut self.entries {
            let Some(mut descriptor) = resources.remove(&entry.domain) else {
                continue;
            };
            descriptor.placement = entry.owner_placement;
            entry.receipt_resource = collector.acquire_resource(owner_id, descriptor.clone());
            entry.receipt_descriptor = entry.receipt_resource.as_ref().map(|_| descriptor);
        }
        self.receipt_owner = Some(owner);
    }

    pub(crate) fn record_receipt_reuse(&self) {
        if let Some(owner) = self.receipt_owner.as_ref() {
            owner.record_reuse(
                crate::models::native_execution_services::current_execution_cache_attempt_id(),
            );
        }
    }

    pub(crate) fn update_receipt_descriptors(
        &mut self,
        resources: Vec<(MemoryDomainKey, RuntimeResourceDescriptor)>,
    ) {
        let mut resources = resources.into_iter().collect::<HashMap<_, _>>();
        for entry in &mut self.entries {
            let (Some(resource), Some(mut descriptor)) = (
                entry.receipt_resource.as_ref(),
                resources.remove(&entry.domain),
            ) else {
                continue;
            };
            descriptor.placement = entry.owner_placement;
            resource.update_descriptor(descriptor.clone());
            entry.receipt_descriptor = Some(descriptor);
        }
    }
    fn refresh_receipt_broker_projection(&self) {
        for entry in &self.entries {
            let Some(resource) = entry.receipt_resource.as_ref() else {
                continue;
            };
            let Some(mut descriptor) = entry.receipt_descriptor.clone() else {
                continue;
            };
            let Some(native) = descriptor.native.as_mut() else {
                continue;
            };
            // Native evidence must describe the same scope + placement as the
            // attached resource. A process-wide row can be numerically valid
            // while attributing another lane's bytes to this owner.
            let usage = self.domain_usage(&entry.domain);
            native.broker_pending_bytes = RuntimeReceiptMetric::Known(usage.pending_bytes);
            native.broker_committed_bytes = RuntimeReceiptMetric::Known(usage.committed_bytes);
            native.broker_unreclaimable_bytes =
                RuntimeReceiptMetric::Known(usage.unreclaimable_bytes);
            resource.update_descriptor(descriptor.clone());
        }
    }

    pub(crate) fn domain_usage(&self, domain: &MemoryDomainKey) -> DeviceMemoryUsage {
        let Some(entry) = self.entries.iter().find(|entry| &entry.domain == domain) else {
            return DeviceMemoryUsage::default();
        };
        let Some(scope_id) = entry.owner_scope_id else {
            return self.broker.usage(domain);
        };
        let accounts = self.broker.lock_accounts();
        let Some(account) = accounts.get(domain) else {
            return DeviceMemoryUsage::default();
        };
        let Some(attributed) = account
            .by_scope
            .get(&scope_id)
            .and_then(|scope| scope.by_placement.get(&entry.owner_placement))
        else {
            return DeviceMemoryUsage {
                exclusive_pending: account.exclusive_pending_children != 0,
                quarantined: account.quarantined,
                ..DeviceMemoryUsage::default()
            };
        };
        DeviceMemoryUsage {
            pending_bytes: attributed.pending_bytes,
            committed_bytes: attributed.committed_bytes,
            unreclaimable_bytes: attributed.unreclaimable_bytes,
            exclusive_pending: account.exclusive_pending_children != 0,
            quarantined: account.quarantined,
        }
    }

    fn transition_receipt_state(&self, next_state: RuntimeResourceState) {
        for entry in &self.entries {
            if let Some(resource) = entry.receipt_resource.as_ref() {
                resource.set_state(next_state);
            }
        }
    }

    /// Remove receipt rows in resource-before-owner order once the broker has
    /// refunded the physical charge. No `Released` resource remains in the
    /// live table: the bounded event history records the release, while live
    /// reconciliation sees either the short retryable transition or no row.
    fn release_receipts(&mut self) {
        for entry in &mut self.entries {
            entry.receipt_resource.take();
            entry.receipt_descriptor = None;
        }
        self.receipt_owner.take();
    }

    /// A quarantined broker charge is intentionally permanent for this
    /// service root. Preserve its live diagnostic rows without leaking guard
    /// objects or making receipt lifetime influence admission.
    fn persist_quarantined_receipts(&mut self) {
        for entry in &mut self.entries {
            if let Some(resource) = entry.receipt_resource.take() {
                resource.persist_for_quarantine();
            }
        }
        if let Some(owner) = self.receipt_owner.take() {
            owner.persist_for_quarantine();
        }
    }

    fn prepare_receipt_descriptor(
        entry: &mut ReservationEntry,
        peak_bytes: u64,
        retained_bytes: u64,
    ) {
        if let Some(mut descriptor) = entry.receipt_descriptor.clone() {
            descriptor.peak = RuntimeReceiptMetric::Known(match descriptor.peak {
                RuntimeReceiptMetric::Known(previous) => previous.max(peak_bytes),
                RuntimeReceiptMetric::Unavailable | RuntimeReceiptMetric::Unknown => peak_bytes,
            });
            descriptor.retained = RuntimeReceiptMetric::Known(match descriptor.retained {
                RuntimeReceiptMetric::Known(previous) => previous.max(retained_bytes),
                RuntimeReceiptMetric::Unavailable | RuntimeReceiptMetric::Unknown => retained_bytes,
            });
            entry.receipt_descriptor = Some(descriptor);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Move envelope receipts onto the consuming residency owner. The batch
    /// still holds the committed ledger row.
    pub(crate) fn take_receipt_pair(
        &mut self,
    ) -> Option<(RuntimeResourceGuard, RuntimeOwnerGuard)> {
        let resource = self.entries.first_mut()?.receipt_resource.take()?;
        let owner = self.receipt_owner.take()?;
        self.entries[0].receipt_descriptor = None;
        Some((resource, owner))
    }

    pub fn is_pending(&self) -> bool {
        self.state == ReservationState::Pending
    }

    pub fn requires_reconciliation(&self) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.requires_reconciliation)
    }

    /// Commits proven upper-bound quotes. Provisional quotes must use
    /// [`Self::reconcile_and_commit`] so requested bytes are never relabelled
    /// as physical commitment merely because allocation happened to succeed.
    pub fn commit_quoted(&mut self) -> Result<(), MemoryPlanningError> {
        self.require_pending()?;
        if let Some(entry) = self
            .entries
            .iter()
            .find(|entry| entry.requires_reconciliation)
        {
            return Err(MemoryPlanningError::ReconciliationRequired {
                domain: entry.domain.clone(),
                resource_id: entry.resource_id.clone(),
            });
        }
        let committed: Vec<(MemoryDomainKey, u64)> = self
            .entries
            .iter()
            .map(|entry| (entry.domain.clone(), entry.quoted_retained_bytes))
            .collect();
        self.commit_entries(&committed)
    }

    /// Reconciles a provisional quote against live post-allocation physical
    /// statistics, then atomically commits every domain. On error the batch
    /// intentionally remains pending: the caller must destroy the candidate's
    /// native owner before dropping this reservation and trying fallback.
    pub fn reconcile_and_commit(
        &mut self,
        reconciliations: &[DomainMemoryReconciliation],
    ) -> Result<(), MemoryPlanningError> {
        self.require_pending()?;
        if reconciliations.len() != self.entries.len() {
            return Err(MemoryPlanningError::ReconciliationSetMismatch {
                expected: self.entries.len(),
                actual: reconciliations.len(),
            });
        }

        let mut by_domain = HashMap::with_capacity(reconciliations.len());
        for reconciliation in reconciliations {
            if by_domain
                .insert(reconciliation.domain.clone(), reconciliation)
                .is_some()
            {
                return Err(MemoryPlanningError::DuplicateMemoryDomain {
                    domain: reconciliation.domain.clone(),
                });
            }
        }

        let mut accounts = self.broker.lock_accounts();
        let mut committed = Vec::with_capacity(self.entries.len());
        for entry in &mut self.entries {
            let reconciliation = by_domain.get(&entry.domain).ok_or_else(|| {
                MemoryPlanningError::MissingDomainReconciliation {
                    domain: entry.domain.clone(),
                }
            })?;
            if reconciliation.actual_retained_bytes > reconciliation.actual_peak_bytes {
                return Err(MemoryPlanningError::InvalidReconciliation {
                    domain: entry.domain.clone(),
                    actual_peak_bytes: reconciliation.actual_peak_bytes,
                    actual_retained_bytes: reconciliation.actual_retained_bytes,
                });
            }
            entry.quarantine_bytes = entry
                .quarantine_bytes
                .max(reconciliation.actual_peak_bytes)
                .max(reconciliation.actual_retained_bytes);
            if entry.requires_reconciliation && !entry.holds_exclusive_gate {
                return Err(MemoryPlanningError::ProvisionalReservationNotExclusive {
                    domain: entry.domain.clone(),
                    resource_id: entry.resource_id.clone(),
                });
            }
            if !entry.requires_reconciliation
                && (reconciliation.actual_peak_bytes > entry.reserved_peak_bytes
                    || reconciliation.actual_retained_bytes > entry.quoted_retained_bytes)
            {
                return Err(MemoryPlanningError::BackendQuoteInvariantViolated {
                    domain: entry.domain.clone(),
                    quoted_peak_bytes: entry.reserved_peak_bytes,
                    quoted_retained_bytes: entry.quoted_retained_bytes,
                    actual_peak_bytes: reconciliation.actual_peak_bytes,
                    actual_retained_bytes: reconciliation.actual_retained_bytes,
                });
            }
            if reconciliation.snapshot_after.confidence == MemoryObservationConfidence::Unknown {
                return Err(MemoryPlanningError::MemoryObservationUnavailable {
                    domain: entry.domain.clone(),
                    resource_id: entry.resource_id.clone(),
                });
            }
            let snapshot = reconciliation.snapshot_after.normalized()?;
            let (policy_ceiling, observed_ceiling) = self.broker.policy.limits(snapshot)?;
            let account = accounts.get(&entry.domain).ok_or_else(|| {
                MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: entry.domain.clone(),
                }
            })?;
            if account.quarantined {
                return Err(MemoryPlanningError::DeviceQuarantined {
                    domain: entry.domain.clone(),
                });
            }
            if !pending_entry_is_consistent(account, entry)
                || !exclusive_entry_is_consistent(account, entry)
            {
                mark_ledger_corruption(
                    accounts
                        .get_mut(&entry.domain)
                        .expect("reservation account exists"),
                );
                return Err(MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: entry.domain.clone(),
                });
            }
            let other_pending = account
                .pending_bytes
                .checked_sub(entry.ledger_charge_bytes)
                .ok_or_else(|| MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: entry.domain.clone(),
                })?;
            let occupied =
                policy_occupied_bytes(account, entry.cohort, entry.observed_ledger_charge_bytes)
                    .ok_or_else(|| MemoryPlanningError::ReservationLedgerCorrupted {
                        domain: entry.domain.clone(),
                    })?;
            let available_owned = policy_ceiling.saturating_sub(occupied);
            // `snapshot_after.free_bytes` already reflects this candidate's
            // live allocation. Only *other observed* pending still needs to
            // be held back from the observed headroom. File-backed mapping
            // holds charge policy, not live free, and must not fail a 330 KiB
            // metadata reconcile against a 5 GiB pack mmap.
            // A zero-byte residual marker proves that this candidate did not
            // grow the domain. Its exclusive gate still protected the
            // observation window, but an already-small heap must not fail the
            // transaction solely because its baseline capacity is below the
            // global headroom policy. Non-zero growth keeps the full live
            // headroom check.
            let other_observed_pending = account
                .observed_pending_bytes
                .saturating_sub(entry.observed_ledger_charge_bytes);
            let observed_safe = reconciliation.actual_peak_bytes == 0
                || snapshot.free_bytes
                    >= self
                        .broker
                        .policy
                        .minimum_headroom_bytes
                        .saturating_add(other_observed_pending);
            if reconciliation.actual_peak_bytes > available_owned || !observed_safe {
                return Err(MemoryPlanningError::PostAllocationBudgetExceeded {
                    domain: entry.domain.clone(),
                    resource_id: entry.resource_id.clone(),
                    actual_peak_bytes: reconciliation.actual_peak_bytes,
                    actual_retained_bytes: reconciliation.actual_retained_bytes,
                    available_owned_bytes: available_owned,
                    other_pending_bytes: other_pending,
                    observed_ceiling,
                });
            }
            account
                .committed_bytes
                .checked_add(reconciliation.actual_retained_bytes)
                .ok_or(MemoryPlanningError::ArithmeticOverflow {
                    operation: "reconciled committed reservation sum",
                })?;
            committed.push((entry.domain.clone(), reconciliation.actual_retained_bytes));
        }
        for entry in &mut self.entries {
            let (_, committed_bytes) = committed
                .iter()
                .find(|(domain, _)| domain == &entry.domain)
                .expect("reconciliation domain set validated above");
            let account = accounts
                .get_mut(&entry.domain)
                .expect("reservation ledger validated above");
            release_pending_bytes(account, entry);
            account.committed_bytes += *committed_bytes;
            add_scoped_committed_bytes(account, entry, *committed_bytes);
            release_exclusive_child(account, entry);
            entry.committed_bytes = *committed_bytes;
            let reconciliation = by_domain
                .get(&entry.domain)
                .expect("reconciliation domain set validated above");
            Self::prepare_receipt_descriptor(
                entry,
                reconciliation.actual_peak_bytes,
                reconciliation.actual_retained_bytes,
            );
        }
        drop(accounts);
        self.refresh_receipt_broker_projection();
        self.transition_receipt_state(RuntimeResourceState::Reconciled);
        self.transition_receipt_state(RuntimeResourceState::Committed);
        self.state = ReservationState::Committed;
        Ok(())
    }

    /// A lost/poisoned backend may intentionally leak its native owner to
    /// avoid an unsafe free. Preserve those bytes; pretending they were
    /// released would allow a guaranteed overcommit.
    ///
    /// A dedicated heap is also quarantined because every consumer of that
    /// domain addresses the failed physical device. A later candidate may
    /// recover that quarantine when its DedicatedDevice snapshot is a healthy
    /// device observation of a usable heap (new backend generation after the
    /// poisoned handle was leaked). `SystemMemory` is different: CPU and
    /// unified-memory accelerators share its capacity but not their health. A
    /// poisoned Metal/UMA backend must leave its unreclaimable charge in the
    /// ledger without disabling the independent CPU fallback. Backend health
    /// remains quarantined by the native backend owner itself. Ledger
    /// corruption still quarantines either domain via the consistency checks
    /// below and does not recover from a snapshot.
    pub fn quarantine(&mut self) {
        if matches!(
            self.state,
            ReservationState::Released | ReservationState::Quarantined
        ) {
            return;
        }
        let mut accounts = self.broker.lock_accounts();
        for entry in &mut self.entries {
            let account = accounts.entry(entry.domain.clone()).or_default();
            let bytes = match self.state {
                ReservationState::Pending => {
                    release_pending_bytes(account, entry);
                    release_exclusive_child(account, entry);
                    entry.quarantine_bytes
                }
                ReservationState::Committed => {
                    release_committed_bytes(account, entry);
                    entry.committed_bytes
                }
                ReservationState::Quarantined | ReservationState::Released => 0,
            };
            if bytes > 0 {
                account.unreclaimable_bytes = account.unreclaimable_bytes.saturating_add(bytes);
                add_scoped_unreclaimable_bytes(account, entry, bytes);
                Self::prepare_receipt_descriptor(entry, bytes, bytes);
            }
            if matches!(entry.domain, MemoryDomainKey::DedicatedDevice { .. }) {
                mark_device_failure_quarantine(account);
            }
        }
        drop(accounts);
        self.refresh_receipt_broker_projection();
        self.transition_receipt_state(RuntimeResourceState::Quarantined);
        self.persist_quarantined_receipts();
        self.state = ReservationState::Quarantined;
    }

    pub fn reserved_peak_bytes(&self, domain: &MemoryDomainKey) -> Option<u64> {
        self.entries
            .iter()
            .find(|entry| &entry.domain == domain)
            .map(|entry| entry.reserved_peak_bytes)
    }

    pub fn committed_bytes(&self, domain: &MemoryDomainKey) -> Option<u64> {
        self.entries
            .iter()
            .find(|entry| &entry.domain == domain)
            .map(|entry| entry.committed_bytes)
    }

    /// Compare only final commitments, never a provisional quote. Even a zero-byte
    /// entry can be the owner's only quarantine handle for a dedicated domain.
    pub(crate) fn is_zero_growth_rebind_of(&self, resident: &Self) -> bool {
        self.state == ReservationState::Committed
            && resident.state == ReservationState::Committed
            && Arc::ptr_eq(&self.broker, &resident.broker)
            && self.entries.iter().all(|entry| {
                entry.committed_bytes == 0
                    && resident.entries.iter().any(|other| {
                        entry.domain == other.domain
                            && entry.owner_scope_id == other.owner_scope_id
                            && entry.owner_placement == other.owner_placement
                    })
            })
    }

    /// Rebinds a still-pending child to a fresh native quote without changing
    /// the candidate-level bytes already reserved atomically. This is used when
    /// an earlier child intentionally mutates backend-private generation before
    /// the engine-owned child validates its token.
    pub fn rebind_quote(
        &mut self,
        requests: &[DomainReservationRequest],
    ) -> Result<(), MemoryPlanningError> {
        if self.entries.is_empty() && requests.is_empty() {
            return Ok(());
        }
        self.require_pending()?;
        if requests.len() != self.entries.len() {
            return Err(MemoryPlanningError::ReconciliationSetMismatch {
                expected: self.entries.len(),
                actual: requests.len(),
            });
        }
        let mut by_domain = HashMap::with_capacity(requests.len());
        for request in requests {
            if by_domain.insert(request.domain.clone(), request).is_some() {
                return Err(MemoryPlanningError::DuplicateMemoryDomain {
                    domain: request.domain.clone(),
                });
            }
        }
        for entry in &self.entries {
            let request = by_domain.get(&entry.domain).ok_or_else(|| {
                MemoryPlanningError::MissingDomainReconciliation {
                    domain: entry.domain.clone(),
                }
            })?;
            if request.peak_bytes > entry.reserved_peak_bytes
                || request.retained_bytes > entry.reserved_peak_bytes
            {
                return Err(MemoryPlanningError::ReboundQuoteExceedsReservation {
                    domain: entry.domain.clone(),
                    resource_id: request.resource_id.clone(),
                    reserved_peak_bytes: entry.reserved_peak_bytes,
                    rebound_peak_bytes: request.peak_bytes,
                    rebound_retained_bytes: request.retained_bytes,
                });
            }
            if request.requires_reconciliation && !entry.holds_exclusive_gate {
                return Err(MemoryPlanningError::ProvisionalReservationNotExclusive {
                    domain: entry.domain.clone(),
                    resource_id: request.resource_id.clone(),
                });
            }
        }
        for entry in &mut self.entries {
            let request = by_domain
                .get(&entry.domain)
                .expect("rebound domain set validated above");
            entry.resource_id = request.resource_id.clone();
            entry.quoted_retained_bytes = request.retained_bytes;
            entry.requires_reconciliation = request.requires_reconciliation;
        }
        Ok(())
    }

    fn require_pending(&self) -> Result<(), MemoryPlanningError> {
        if self.state == ReservationState::Pending {
            Ok(())
        } else {
            Err(MemoryPlanningError::InvalidReservationTransition)
        }
    }

    fn commit_entries(
        &mut self,
        committed: &[(MemoryDomainKey, u64)],
    ) -> Result<(), MemoryPlanningError> {
        self.require_pending()?;
        if committed.len() != self.entries.len() {
            return Err(MemoryPlanningError::ReconciliationSetMismatch {
                expected: self.entries.len(),
                actual: committed.len(),
            });
        }
        let mut accounts = self.broker.lock_accounts();
        for entry in &self.entries {
            let (_, committed_bytes) = committed
                .iter()
                .find(|(domain, _)| domain == &entry.domain)
                .ok_or_else(|| MemoryPlanningError::MissingDomainReconciliation {
                    domain: entry.domain.clone(),
                })?;
            let account = accounts.get(&entry.domain).ok_or_else(|| {
                MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: entry.domain.clone(),
                }
            })?;
            if !pending_entry_is_consistent(account, entry)
                || !exclusive_entry_is_consistent(account, entry)
            {
                mark_ledger_corruption(
                    accounts
                        .get_mut(&entry.domain)
                        .expect("reservation account exists"),
                );
                return Err(MemoryPlanningError::ReservationLedgerCorrupted {
                    domain: entry.domain.clone(),
                });
            }
            account
                .committed_bytes
                .checked_add(*committed_bytes)
                .ok_or(MemoryPlanningError::ArithmeticOverflow {
                    operation: "committed reservation sum",
                })?;
        }
        for entry in &mut self.entries {
            let (_, committed_bytes) = committed
                .iter()
                .find(|(domain, _)| domain == &entry.domain)
                .expect("validated above");
            let account = accounts.get_mut(&entry.domain).expect("validated above");
            release_pending_bytes(account, entry);
            account.committed_bytes += *committed_bytes;
            add_scoped_committed_bytes(account, entry, *committed_bytes);
            release_exclusive_child(account, entry);
            entry.committed_bytes = *committed_bytes;
            Self::prepare_receipt_descriptor(entry, *committed_bytes, *committed_bytes);
        }
        drop(accounts);
        self.refresh_receipt_broker_projection();
        self.transition_receipt_state(RuntimeResourceState::Committed);
        self.state = ReservationState::Committed;
        Ok(())
    }

    fn release(&mut self) {
        if matches!(
            self.state,
            ReservationState::Released | ReservationState::Quarantined
        ) {
            return;
        }
        let mut accounts = self.broker.lock_accounts();
        for entry in &self.entries {
            let account = accounts.entry(entry.domain.clone()).or_default();
            match self.state {
                ReservationState::Pending => {
                    release_pending_bytes(account, entry);
                    release_exclusive_child(account, entry);
                }
                ReservationState::Committed => {
                    release_committed_bytes(account, entry);
                }
                ReservationState::Quarantined | ReservationState::Released => {}
            }
        }
        drop(accounts);
        self.release_receipts();
        self.state = ReservationState::Released;
    }
}

fn mark_ledger_corruption(account: &mut DomainAccount) {
    account.quarantined = true;
    account.quarantine_kind = DomainQuarantineKind::LedgerCorruption;
}

fn mark_device_failure_quarantine(account: &mut DomainAccount) {
    account.quarantined = true;
    if account.quarantine_kind != DomainQuarantineKind::LedgerCorruption {
        account.quarantine_kind = DomainQuarantineKind::DeviceFailure;
    }
}

fn try_recover_dedicated_device_failure(
    account: &mut DomainAccount,
    domain: &MemoryDomainKey,
    snapshot: DeviceMemorySnapshot,
) -> bool {
    if !matches!(domain, MemoryDomainKey::DedicatedDevice { .. }) {
        return false;
    }
    if account.quarantine_kind != DomainQuarantineKind::DeviceFailure {
        return false;
    }
    if account.pending_bytes != 0
        || account.committed_bytes != 0
        || account.exclusive_pending_children != 0
    {
        return false;
    }
    if !matches!(
        snapshot.confidence,
        MemoryObservationConfidence::DeviceSnapshot | MemoryObservationConfidence::WorkingSetBudget
    ) || snapshot.total_bytes == 0
        || snapshot.free_bytes == 0
    {
        return false;
    }
    account.quarantined = false;
    account.quarantine_kind = DomainQuarantineKind::None;
    account.unreclaimable_bytes = 0;
    for scoped in account.by_scope.values_mut() {
        scoped.unreclaimable_bytes = 0;
        for placement in scoped.by_placement.values_mut() {
            placement.unreclaimable_bytes = 0;
        }
    }
    true
}

fn release_exclusive_child(account: &mut DomainAccount, entry: &ReservationEntry) {
    if entry.holds_exclusive_gate {
        if account.exclusive_pending_cohort != Some(entry.cohort)
            || account.exclusive_pending_children == 0
        {
            mark_ledger_corruption(account);
            return;
        }
        account.exclusive_pending_children -= 1;
        if account.exclusive_pending_children == 0 {
            account.exclusive_pending_cohort = None;
        }
    }
}

fn policy_occupied_bytes(
    account: &DomainAccount,
    cohort: ReservationCohortKey,
    exclude_observed_bytes: u64,
) -> Option<u64> {
    let same_cohort_pending = account
        .pending_bytes_by_cohort
        .get(&cohort)
        .copied()
        .unwrap_or(0);
    let other_cohort_pending = account.pending_bytes.checked_sub(same_cohort_pending)?;
    let same_cohort_observed = account
        .observed_pending_bytes_by_cohort
        .get(&cohort)
        .copied()
        .unwrap_or(0)
        .saturating_sub(exclude_observed_bytes);
    account
        .committed_bytes
        .checked_add(account.unreclaimable_bytes)?
        .checked_add(same_cohort_observed)?
        .checked_add(other_cohort_pending)
}

fn domain_account_is_consistent(account: &DomainAccount) -> bool {
    let cohort_sum = account
        .pending_bytes_by_cohort
        .values()
        .try_fold(0_u64, |total, bytes| total.checked_add(*bytes));
    if cohort_sum != Some(account.pending_bytes) {
        return false;
    }
    if account.observed_pending_bytes > account.pending_bytes {
        return false;
    }
    if account.host_forecasts.iter().any(|(cohort, bytes)| {
        *bytes == 0
            || account
                .pending_bytes_by_cohort
                .get(cohort)
                .is_none_or(|total| bytes > total)
    }) {
        return false;
    }
    let observed_cohort_sum = account
        .observed_pending_bytes_by_cohort
        .values()
        .try_fold(0_u64, |total, bytes| total.checked_add(*bytes));
    if observed_cohort_sum != Some(account.observed_pending_bytes) {
        return false;
    }
    if account
        .observed_pending_bytes_by_cohort
        .iter()
        .any(|(cohort, observed)| {
            *observed
                > account
                    .pending_bytes_by_cohort
                    .get(cohort)
                    .copied()
                    .unwrap_or(0)
        })
    {
        return false;
    }
    let scoped = account.by_scope.values().try_fold(
        (0_u64, 0_u64, 0_u64),
        |(pending, committed, unreclaimable), scope| {
            let placement_totals = scope.by_placement.values().try_fold(
                (0_u64, 0_u64, 0_u64),
                |(placement_pending, placement_committed, placement_unreclaimable), placement| {
                    Some((
                        placement_pending.checked_add(placement.pending_bytes)?,
                        placement_committed.checked_add(placement.committed_bytes)?,
                        placement_unreclaimable.checked_add(placement.unreclaimable_bytes)?,
                    ))
                },
            )?;
            if placement_totals
                != (
                    scope.pending_bytes,
                    scope.committed_bytes,
                    scope.unreclaimable_bytes,
                )
            {
                return None;
            }
            Some((
                pending.checked_add(scope.pending_bytes)?,
                committed.checked_add(scope.committed_bytes)?,
                unreclaimable.checked_add(scope.unreclaimable_bytes)?,
            ))
        },
    );
    if scoped.is_none_or(|(pending, committed, unreclaimable)| {
        pending > account.pending_bytes
            || committed > account.committed_bytes
            || unreclaimable > account.unreclaimable_bytes
    }) {
        return false;
    }

    match (
        account.exclusive_pending_children,
        account.exclusive_pending_cohort,
    ) {
        (0, None) => true,
        (0, Some(_)) | (_, None) => false,
        (_, Some(cohort)) => {
            account.pending_bytes == 0 || account.pending_bytes_by_cohort.contains_key(&cohort)
        }
    }
}

fn pending_entry_is_consistent(account: &DomainAccount, entry: &ReservationEntry) -> bool {
    let charge = entry.ledger_charge_bytes;
    let scope_consistent = charge == 0
        || entry.owner_scope_id.is_none_or(|scope_id| {
            account.by_scope.get(&scope_id).is_some_and(|scope| {
                scope.pending_bytes >= charge
                    && scope
                        .by_placement
                        .get(&entry.owner_placement)
                        .is_some_and(|placement| placement.pending_bytes >= charge)
            })
        });
    scope_consistent
        && account.pending_bytes >= charge
        && account.observed_pending_bytes >= entry.observed_ledger_charge_bytes
        && account
            .pending_bytes_by_cohort
            .get(&entry.cohort)
            .map_or(charge == 0, |bytes| *bytes >= charge)
        && account
            .observed_pending_bytes_by_cohort
            .get(&entry.cohort)
            .copied()
            .unwrap_or(0)
            >= entry.observed_ledger_charge_bytes
}

fn exclusive_entry_is_consistent(account: &DomainAccount, entry: &ReservationEntry) -> bool {
    !entry.holds_exclusive_gate
        || (account.exclusive_pending_cohort == Some(entry.cohort)
            && account.exclusive_pending_children > 0)
}

fn charge_pending_bytes(
    account: &mut DomainAccount,
    domain: &MemoryDomainKey,
    cohort: ReservationCohortKey,
    bytes: u64,
    observed_bytes: u64,
    owner_scope_id: Option<NativeExecutionScopeId>,
    owner_placement: RuntimeOwnerPlacement,
) -> Result<(), MemoryPlanningError> {
    if observed_bytes > bytes {
        return Err(MemoryPlanningError::InvalidDomainFootprint {
            domain: domain.clone(),
            peak_bytes: bytes,
            retained_bytes: observed_bytes,
        });
    }
    if bytes == 0 {
        return Ok(());
    }
    let next_pending = account.pending_bytes.checked_add(bytes).ok_or(
        MemoryPlanningError::ArithmeticOverflow {
            operation: "pending reservation sum",
        },
    )?;
    let next_cohort = account
        .pending_bytes_by_cohort
        .get(&cohort)
        .copied()
        .unwrap_or(0)
        .checked_add(bytes)
        .ok_or(MemoryPlanningError::ArithmeticOverflow {
            operation: "pending reservation sum",
        })?;
    let scoped_next = if let Some(scope_id) = owner_scope_id {
        let scoped = account.by_scope.get(&scope_id);
        let next_scoped = scoped
            .map(|account| account.pending_bytes)
            .unwrap_or(0)
            .checked_add(bytes)
            .ok_or(MemoryPlanningError::ArithmeticOverflow {
                operation: "scoped pending reservation sum",
            })?;
        let next_placement = scoped
            .and_then(|account| account.by_placement.get(&owner_placement))
            .map(|account| account.pending_bytes)
            .unwrap_or(0)
            .checked_add(bytes)
            .ok_or(MemoryPlanningError::ArithmeticOverflow {
                operation: "scoped placement pending reservation sum",
            })?;
        Some((scope_id, next_scoped, next_placement))
    } else {
        None
    };
    account.pending_bytes = next_pending;
    account.observed_pending_bytes = account
        .observed_pending_bytes
        .checked_add(observed_bytes)
        .ok_or(MemoryPlanningError::ArithmeticOverflow {
            operation: "observed pending reservation sum",
        })?;
    if observed_bytes > 0 {
        let next_observed_cohort = account
            .observed_pending_bytes_by_cohort
            .get(&cohort)
            .copied()
            .unwrap_or(0)
            .checked_add(observed_bytes)
            .ok_or(MemoryPlanningError::ArithmeticOverflow {
                operation: "observed pending reservation sum",
            })?;
        account
            .observed_pending_bytes_by_cohort
            .insert(cohort, next_observed_cohort);
    }
    account.pending_bytes_by_cohort.insert(cohort, next_cohort);
    if let Some((scope_id, next_scoped, next_placement)) = scoped_next {
        let scoped = account.by_scope.entry(scope_id).or_default();
        scoped.pending_bytes = next_scoped;
        scoped
            .by_placement
            .entry(owner_placement)
            .or_default()
            .pending_bytes = next_placement;
    }
    Ok(())
}

fn release_pending_bytes(account: &mut DomainAccount, entry: &ReservationEntry) {
    if entry.ledger_charge_bytes > 0 && !domain_account_is_consistent(account) {
        mark_ledger_corruption(account);
        return;
    }
    if entry.host_forecast {
        let remaining = account
            .host_forecasts
            .get(&entry.cohort)
            .and_then(|bytes| bytes.checked_sub(entry.ledger_charge_bytes));
        match remaining {
            Some(0) => {
                account.host_forecasts.remove(&entry.cohort);
            }
            Some(n) => {
                account.host_forecasts.insert(entry.cohort, n);
            }
            None => {
                mark_ledger_corruption(account);
                return;
            }
        }
    }
    let cohort_left = account
        .pending_bytes_by_cohort
        .get(&entry.cohort)
        .copied()
        .unwrap_or(0);
    let bytes = entry
        .ledger_charge_bytes
        .min(cohort_left)
        .min(account.pending_bytes);
    subtract_pending_bytes(account, entry.cohort, bytes, entry);
    let observed = entry
        .observed_ledger_charge_bytes
        .min(account.observed_pending_bytes);
    account.observed_pending_bytes -= observed;
    if observed > 0 {
        match account
            .observed_pending_bytes_by_cohort
            .get_mut(&entry.cohort)
        {
            Some(left) => {
                *left = left.saturating_sub(observed);
                if *left == 0 {
                    account
                        .observed_pending_bytes_by_cohort
                        .remove(&entry.cohort);
                }
            }
            None => mark_ledger_corruption(account),
        }
    }
}

fn subtract_pending_bytes(
    account: &mut DomainAccount,
    cohort: ReservationCohortKey,
    bytes: u64,
    prefer: &ReservationEntry,
) {
    if bytes == 0 {
        return;
    }
    let Some(next_total) = account.pending_bytes.checked_sub(bytes) else {
        mark_ledger_corruption(account);
        return;
    };
    let Some(current_cohort) = account.pending_bytes_by_cohort.get(&cohort).copied() else {
        mark_ledger_corruption(account);
        return;
    };
    let Some(next_cohort) = current_cohort.checked_sub(bytes) else {
        mark_ledger_corruption(account);
        return;
    };
    account.pending_bytes = next_total;
    if next_cohort == 0 {
        account.pending_bytes_by_cohort.remove(&cohort);
    } else {
        *account
            .pending_bytes_by_cohort
            .get_mut(&cohort)
            .expect("cohort reservation validated above") = next_cohort;
    }

    if account.by_scope.is_empty() {
        return;
    }

    let mut left = bytes;
    let mut order = Vec::new();
    if let Some(scope_id) = prefer.owner_scope_id {
        order.push(scope_id);
    }
    for scope_id in account.by_scope.keys().copied() {
        if !order.contains(&scope_id) {
            order.push(scope_id);
        }
    }
    for scope_id in order {
        if left == 0 {
            break;
        }
        let Some(scoped) = account.by_scope.get_mut(&scope_id) else {
            continue;
        };
        let mut placements = Vec::new();
        if prefer.owner_scope_id == Some(scope_id) {
            placements.push(prefer.owner_placement);
        }
        for placement in scoped.by_placement.keys().copied() {
            if !placements.contains(&placement) {
                placements.push(placement);
            }
        }
        for placement in placements {
            if left == 0 {
                break;
            }
            let Some(placement_account) = scoped.by_placement.get_mut(&placement) else {
                continue;
            };
            let take = left.min(placement_account.pending_bytes);
            if take == 0 {
                continue;
            }
            placement_account.pending_bytes -= take;
            scoped.pending_bytes = scoped.pending_bytes.saturating_sub(take);
            left -= take;
        }
    }
    if left != 0 {
        mark_ledger_corruption(account);
    }
}

fn release_committed_bytes(account: &mut DomainAccount, entry: &ReservationEntry) {
    let Some(next) = account.committed_bytes.checked_sub(entry.committed_bytes) else {
        mark_ledger_corruption(account);
        return;
    };
    let scoped_next = if let Some(scope_id) = entry.owner_scope_id {
        let Some(scoped) = account.by_scope.get(&scope_id) else {
            mark_ledger_corruption(account);
            return;
        };
        let Some(next_scoped) = scoped.committed_bytes.checked_sub(entry.committed_bytes) else {
            mark_ledger_corruption(account);
            return;
        };
        let Some(placement) = scoped.by_placement.get(&entry.owner_placement) else {
            mark_ledger_corruption(account);
            return;
        };
        let Some(next_placement) = placement.committed_bytes.checked_sub(entry.committed_bytes)
        else {
            mark_ledger_corruption(account);
            return;
        };
        Some((scope_id, next_scoped, next_placement))
    } else {
        None
    };

    account.committed_bytes = next;
    if let Some((scope_id, next_scoped, next_placement)) = scoped_next {
        let scoped = account
            .by_scope
            .get_mut(&scope_id)
            .expect("scoped reservation validated above");
        scoped.committed_bytes = next_scoped;
        scoped
            .by_placement
            .get_mut(&entry.owner_placement)
            .expect("placement reservation validated above")
            .committed_bytes = next_placement;
    }
}

fn add_scoped_committed_bytes(account: &mut DomainAccount, entry: &ReservationEntry, bytes: u64) {
    if let Some(scope_id) = entry.owner_scope_id {
        let scoped = account.by_scope.entry(scope_id).or_default();
        let placement = scoped
            .by_placement
            .entry(entry.owner_placement)
            .or_default();
        let (Some(next_scoped), Some(next_placement)) = (
            scoped.committed_bytes.checked_add(bytes),
            placement.committed_bytes.checked_add(bytes),
        ) else {
            mark_ledger_corruption(account);
            return;
        };
        scoped.committed_bytes = next_scoped;
        placement.committed_bytes = next_placement;
    }
}

fn add_scoped_unreclaimable_bytes(
    account: &mut DomainAccount,
    entry: &ReservationEntry,
    bytes: u64,
) {
    if let Some(scope_id) = entry.owner_scope_id {
        let scoped = account.by_scope.entry(scope_id).or_default();
        let placement = scoped
            .by_placement
            .entry(entry.owner_placement)
            .or_default();
        let (Some(next_scoped), Some(next_placement)) = (
            scoped.unreclaimable_bytes.checked_add(bytes),
            placement.unreclaimable_bytes.checked_add(bytes),
        ) else {
            mark_ledger_corruption(account);
            return;
        };
        scoped.unreclaimable_bytes = next_scoped;
        placement.unreclaimable_bytes = next_placement;
    }
}

impl Drop for DeviceMemoryReservationBatch {
    fn drop(&mut self) {
        self.release();
    }
}

impl MappingForecast {
    fn release_remaining(&mut self) {
        let mut accounts = self.broker.lock_accounts();
        let Some(account) = accounts.get_mut(&self.domain) else {
            return;
        };
        let Some(mut envelope) = account.mapping_envelopes.remove(&self.key) else {
            return;
        };
        if envelope.generation != self.generation {
            account.mapping_envelopes.insert(self.key, envelope);
            return;
        }
        if let Some(count) = envelope.handles.get_mut(&self.cohort) {
            *count -= 1;
            if *count == 0 {
                envelope.handles.remove(&self.cohort);
            }
        }
        if !envelope.handles.is_empty() {
            account.mapping_envelopes.insert(self.key, envelope);
            return;
        }
        if envelope.pending_bytes > 0 {
            let donor = ReservationEntry {
                domain: self.domain.clone(),
                resource_id: "mapping-envelope".to_string(),
                reserved_peak_bytes: envelope.pending_bytes,
                ledger_charge_bytes: envelope.pending_bytes,
                observed_ledger_charge_bytes: 0,
                quoted_retained_bytes: envelope.pending_bytes,
                committed_bytes: 0,
                requires_reconciliation: false,
                holds_exclusive_gate: false,
                host_forecast: false,
                cohort: envelope.charged_to,
                owner_scope_id: envelope.owner_scope_id,
                owner_placement: envelope.owner_placement,
                quarantine_bytes: envelope.pending_bytes,
                receipt_resource: None,
                receipt_descriptor: None,
            };
            release_pending_bytes(account, &donor);
        }
        drop(accounts);
        envelope.receipt_resource.take();
        envelope.receipt_owner.take();
    }
}

impl Drop for MappingForecast {
    fn drop(&mut self) {
        self.release_remaining();
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MemoryPlanningError {
    #[error("physical device key must not be empty")]
    EmptyPhysicalDeviceKey,
    #[error("memory resource id must not be empty")]
    EmptyResourceId,
    #[error("memory resource '{resource_id}' has no live execution phase")]
    EmptyPhaseSet { resource_id: String },
    #[error("memory snapshot is invalid: free_bytes={free_bytes}, total_bytes={total_bytes}")]
    InvalidMemorySnapshot { free_bytes: u64, total_bytes: u64 },
    #[error("device owned-memory fraction is invalid: basis_points={basis_points}")]
    InvalidOwnedFraction { basis_points: u16 },
    #[error(
        "memory resource '{resource_id}' has invalid incremental commitment: peak={incremental_peak_bytes:?}, retained={incremental_retained_bytes:?}"
    )]
    InvalidCommitmentBound {
        resource_id: String,
        incremental_peak_bytes: Option<u64>,
        incremental_retained_bytes: Option<u64>,
    },
    #[error(
        "memory domain {domain} has an invalid footprint: peak={peak_bytes}, retained={retained_bytes}"
    )]
    InvalidDomainFootprint {
        domain: MemoryDomainKey,
        peak_bytes: u64,
        retained_bytes: u64,
    },
    #[error("memory domain {domain} appears more than once in one atomic operation")]
    DuplicateMemoryDomain { domain: MemoryDomainKey },
    #[error("one atomic memory reservation mixed distinct execution cohorts")]
    MixedReservationCohorts,
    #[error("memory reservation placement set mismatch: expected={expected}, actual={actual}")]
    ReservationPlacementSetMismatch { expected: usize, actual: usize },
    #[error("a diagnostic memory placement requires an execution-service scope")]
    ReservationPlacementWithoutScope,
    #[error("memory capacity is unproven for resource '{resource_id}'")]
    CapacityUnproven { resource_id: String },
    #[error("memory observation is unavailable for {domain} while reserving '{resource_id}'")]
    MemoryObservationUnavailable {
        domain: MemoryDomainKey,
        resource_id: String,
    },
    #[error("memory domain {domain} is quarantined after a terminal device failure")]
    DeviceQuarantined { domain: MemoryDomainKey },
    #[error(
        "memory domain {domain} is held exclusively by another provisional candidate while reserving '{resource_id}': pending={pending_bytes}, exclusive_children={exclusive_pending_children}"
    )]
    DeviceDomainBusy {
        domain: MemoryDomainKey,
        resource_id: String,
        pending_bytes: u64,
        exclusive_pending_children: u32,
    },
    #[error(
        "device memory budget exceeded for {domain} while reserving '{resource_id}': requested={requested_bytes}, available={available_bytes}, pending={pending_bytes}, committed={committed_bytes}, unreclaimable={unreclaimable_bytes}, policy_ceiling={policy_ceiling}, observed_ceiling={observed_ceiling}"
    )]
    DeviceBudgetExceeded {
        domain: MemoryDomainKey,
        resource_id: String,
        requested_bytes: u64,
        pending_bytes: u64,
        committed_bytes: u64,
        unreclaimable_bytes: u64,
        policy_ceiling: u64,
        observed_ceiling: u64,
        available_bytes: u64,
    },
    #[error(
        "provisional memory quote for {domain} ('{resource_id}') requires post-allocation reconciliation"
    )]
    ReconciliationRequired {
        domain: MemoryDomainKey,
        resource_id: String,
    },
    #[error(
        "provisional memory reservation for {domain} ('{resource_id}') is missing its exclusive domain gate"
    )]
    ProvisionalReservationNotExclusive {
        domain: MemoryDomainKey,
        resource_id: String,
    },
    #[error("memory reconciliation domain set mismatch: expected={expected}, actual={actual}")]
    ReconciliationSetMismatch { expected: usize, actual: usize },
    #[error("memory reconciliation is missing domain {domain}")]
    MissingDomainReconciliation { domain: MemoryDomainKey },
    #[error(
        "memory reconciliation for {domain} is invalid: actual_peak={actual_peak_bytes}, actual_retained={actual_retained_bytes}"
    )]
    InvalidReconciliation {
        domain: MemoryDomainKey,
        actual_peak_bytes: u64,
        actual_retained_bytes: u64,
    },
    #[error(
        "backend memory quote invariant was violated for {domain}: quoted_peak={quoted_peak_bytes}, quoted_retained={quoted_retained_bytes}, actual_peak={actual_peak_bytes}, actual_retained={actual_retained_bytes}"
    )]
    BackendQuoteInvariantViolated {
        domain: MemoryDomainKey,
        quoted_peak_bytes: u64,
        quoted_retained_bytes: u64,
        actual_peak_bytes: u64,
        actual_retained_bytes: u64,
    },
    #[error(
        "fresh native quote for {domain} ('{resource_id}') exceeds its atomic child reservation: reserved_peak={reserved_peak_bytes}, rebound_peak={rebound_peak_bytes}, rebound_retained={rebound_retained_bytes}"
    )]
    ReboundQuoteExceedsReservation {
        domain: MemoryDomainKey,
        resource_id: String,
        reserved_peak_bytes: u64,
        rebound_peak_bytes: u64,
        rebound_retained_bytes: u64,
    },
    #[error(
        "post-allocation memory budget exceeded for {domain} ('{resource_id}'): peak={actual_peak_bytes}, retained={actual_retained_bytes}, owned_available={available_owned_bytes}, other_pending={other_pending_bytes}, observed_ceiling={observed_ceiling}"
    )]
    PostAllocationBudgetExceeded {
        domain: MemoryDomainKey,
        resource_id: String,
        actual_peak_bytes: u64,
        actual_retained_bytes: u64,
        available_owned_bytes: u64,
        other_pending_bytes: u64,
        observed_ceiling: u64,
    },
    #[error("memory reservation ledger is inconsistent for {domain}")]
    ReservationLedgerCorrupted { domain: MemoryDomainKey },
    #[error("memory reservation is not pending and cannot be committed")]
    InvalidReservationTransition,
    #[error("memory planning arithmetic overflowed during {operation}")]
    ArithmeticOverflow { operation: &'static str },
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn domain() -> MemoryDomainKey {
        MemoryDomainKey::DedicatedDevice {
            physical_device: PhysicalDeviceKey::new("0000:01:00.0").unwrap(),
            heap_index: 0,
        }
    }

    fn snapshot(free: u64) -> DeviceMemorySnapshot {
        DeviceMemorySnapshot {
            free_bytes: free,
            total_bytes: 8 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        }
    }

    fn request(
        domain: MemoryDomainKey,
        free: u64,
        peak_bytes: u64,
        retained_bytes: u64,
        resource_id: &str,
    ) -> DomainReservationRequest {
        DomainReservationRequest {
            domain,
            snapshot: snapshot(free),
            peak_bytes,
            retained_bytes,
            observed_peak_bytes: None,
            requires_reconciliation: false,
            resource_id: resource_id.to_string(),
            cohort_id: None,
        }
    }

    #[test]
    fn phase_peak_uses_maximum_overlap_not_sum_of_all_workspaces() {
        let domain = domain();
        let footprint = AllocationFootprint::new(vec![
            MemoryClaim {
                resource_id: "weights".to_string(),
                domain: domain.clone(),
                requested_bytes: 4 * GIB,
                incremental_peak_bytes: Some(4 * GIB),
                incremental_retained_bytes: Some(4 * GIB),
                confidence: QuoteConfidence::ExactCommitted,
                lifetime: AllocationLifetime::PackShared,
                phases: PhaseSet::ALL,
            },
            MemoryClaim {
                resource_id: "kv".to_string(),
                domain: domain.clone(),
                requested_bytes: GIB / 4,
                incremental_peak_bytes: Some(GIB / 4),
                incremental_retained_bytes: Some(GIB / 4),
                confidence: QuoteConfidence::ExactCommitted,
                lifetime: AllocationLifetime::SessionResident,
                phases: PhaseSet::range(
                    ExecutionPhase::DecoderPrefill,
                    ExecutionPhase::DecoderStep,
                ),
            },
            MemoryClaim {
                resource_id: "encoder-workspace".to_string(),
                domain: domain.clone(),
                requested_bytes: GIB,
                incremental_peak_bytes: Some(GIB),
                incremental_retained_bytes: Some(0),
                confidence: QuoteConfidence::CommittedUpperBound,
                lifetime: AllocationLifetime::PhaseTransient,
                phases: PhaseSet::one(ExecutionPhase::Encoder),
            },
            MemoryClaim {
                resource_id: "decoder-workspace".to_string(),
                domain: domain.clone(),
                requested_bytes: GIB / 2,
                incremental_peak_bytes: Some(GIB / 2),
                incremental_retained_bytes: Some(GIB / 2),
                confidence: QuoteConfidence::CommittedUpperBound,
                lifetime: AllocationLifetime::RunnerRetainedHighWater,
                phases: PhaseSet::range(
                    ExecutionPhase::DecoderPrefill,
                    ExecutionPhase::DecoderStep,
                ),
            },
        ]);
        // Encoder peak = 5 GiB. Decoder peak = 4.75 GiB. A naive sum would
        // incorrectly report 5.75 GiB.
        assert_eq!(footprint.peak_bytes(&domain).unwrap(), 5 * GIB);
        assert_eq!(footprint.retained_bytes(&domain).unwrap(), 19 * GIB / 4);
    }

    #[test]
    fn two_concurrent_sessions_reserve_atomically() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: GIB,
        }));
        let first = broker
            .try_reserve_batch(vec![request(
                domain(),
                7 * GIB,
                4 * GIB,
                4 * GIB,
                "session-a",
            )])
            .unwrap();
        let second = broker.try_reserve_batch(vec![request(
            domain(),
            7 * GIB,
            4 * GIB,
            4 * GIB,
            "session-b",
        )]);
        assert!(matches!(
            second,
            Err(MemoryPlanningError::DeviceBudgetExceeded { .. })
        ));
        assert_eq!(broker.usage(&domain()).pending_bytes, 4 * GIB);
        drop(first);
        assert_eq!(broker.usage(&domain()).pending_bytes, 0);
    }

    #[test]
    fn dedicated_sample_skips_system_memory_and_pending_plans() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut lease = broker
            .try_reserve_batch(vec![
                request(domain(), 7 * GIB, GIB, GIB / 2, "weights"),
                request(MemoryDomainKey::SystemMemory, 7 * GIB, GIB, GIB, "mapped"),
            ])
            .unwrap();
        assert_eq!(broker.committed_dedicated_bytes(), 0);
        lease.commit_quoted().unwrap();
        assert_eq!(broker.committed_dedicated_bytes(), GIB / 2);
        drop(lease);
        assert_eq!(broker.committed_dedicated_bytes(), 0);
    }

    #[test]
    fn committed_lease_is_refunded_only_when_actual_owner_drops() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut lease = broker
            .try_reserve_batch(vec![request(
                domain(),
                7 * GIB,
                GIB,
                GIB / 2,
                "resident-kv",
            )])
            .unwrap();
        lease.commit_quoted().unwrap();
        assert_eq!(broker.usage(&domain()).committed_bytes, GIB / 2);
        drop(lease);
        assert_eq!(broker.usage(&domain()).committed_bytes, 0);
    }

    #[test]
    fn multi_domain_candidate_is_all_or_nothing() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: GIB,
        }));
        let host = MemoryDomainKey::SystemMemory;
        let result = broker.try_reserve_batch(vec![
            request(domain(), 7 * GIB, GIB, GIB, "gpu"),
            request(host.clone(), GIB, 1, 1, "host"),
        ]);
        assert!(matches!(
            result,
            Err(MemoryPlanningError::DeviceBudgetExceeded { domain, .. }) if domain == host
        ));
        assert_eq!(broker.usage(&domain()).pending_bytes, 0);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            0
        );
    }

    #[test]
    fn provisional_quote_requires_live_reconciliation() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut provisional = request(domain(), 7 * GIB, GIB, GIB / 2, "vulkan-private");
        provisional.requires_reconciliation = true;
        let mut lease = broker.try_reserve_batch(vec![provisional]).unwrap();
        assert!(matches!(
            lease.commit_quoted(),
            Err(MemoryPlanningError::ReconciliationRequired { .. })
        ));
        lease
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: domain(),
                actual_peak_bytes: GIB + GIB / 4,
                actual_retained_bytes: 3 * GIB / 4,
                snapshot_after: snapshot(6 * GIB),
            }])
            .unwrap();
        assert_eq!(lease.committed_bytes(&domain()), Some(3 * GIB / 4));
        assert_eq!(broker.usage(&domain()).committed_bytes, 3 * GIB / 4);
    }

    #[test]
    fn zero_growth_rebind_requires_committed_coverage_of_every_domain() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let host = request(MemoryDomainKey::SystemMemory, 7 * GIB, GIB, 0, "transfer");
        let device = request(domain(), 7 * GIB, 0, 0, "device-marker");
        let mut resident = broker.try_reserve_batch(vec![host.clone()]).unwrap();
        resident.commit_quoted().unwrap();
        let mut both = broker
            .try_reserve_batch(vec![host.clone(), device.clone()])
            .unwrap();
        both.commit_quoted().unwrap();
        assert!(!both.is_zero_growth_rebind_of(&resident));
        assert!(resident.is_zero_growth_rebind_of(&both));

        let mut pending = broker.try_reserve_batch(vec![host, device]).unwrap();
        assert!(!pending.is_zero_growth_rebind_of(&both));
        pending.commit_quoted().unwrap();
        assert!(pending.is_zero_growth_rebind_of(&both));
        both.quarantine();
        assert!(!pending.is_zero_growth_rebind_of(&both));
        assert!(broker.usage(&domain()).quarantined);
    }

    #[test]
    fn zero_growth_rebind_requires_same_broker_scope_and_placement() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let other_broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let scope = NativeExecutionScopeId::next();
        let commit = |broker: &Arc<DeviceMemoryBrokerSet>, scope, placement| {
            let mut lease = broker
                .try_reserve_batch_for_scope_and_placement(
                    vec![request(
                        MemoryDomainKey::SystemMemory,
                        7 * GIB,
                        0,
                        0,
                        "rebind",
                    )],
                    Some(scope),
                    placement,
                )
                .unwrap();
            lease.commit_quoted().unwrap();
            lease
        };
        let host = RuntimeOwnerPlacement::HostNeutral;
        let resident = commit(&broker, scope, host);
        assert!(commit(&broker, scope, host).is_zero_growth_rebind_of(&resident));
        assert!(!commit(&other_broker, scope, host).is_zero_growth_rebind_of(&resident));
        let other_scope = NativeExecutionScopeId::next();
        assert!(!commit(&broker, other_scope, host).is_zero_growth_rebind_of(&resident));

        let collector = RuntimeReceiptCollector::new_for_test(scope, 8).unwrap();
        let lane = |device| {
            RuntimeOwnerPlacement::LaneBound(
                collector
                    .lane_projection(
                        crate::device::execution_route::ExecutionProvider::Cuda,
                        device,
                        crate::device::execution_policy::ExecutionPlacement::FullDevice,
                        crate::ggml_runtime::GgmlCpuGraphBackend::Gpu,
                    )
                    .unwrap(),
            )
        };
        let first = commit(&broker, scope, lane("cuda:0"));
        assert!(commit(&broker, scope, lane("cuda:0")).is_zero_growth_rebind_of(&first));
        assert!(!commit(&broker, scope, lane("cuda:1")).is_zero_growth_rebind_of(&first));
    }

    #[test]
    fn zero_growth_rebind_uses_reconciled_bytes_not_provisional_quote() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let reconcile = |bytes| {
            let mut quote = request(domain(), 7 * GIB, 0, 0, "provisional");
            quote.requires_reconciliation = true;
            let mut lease = broker.try_reserve_batch(vec![quote]).unwrap();
            lease
                .reconcile_and_commit(&[DomainMemoryReconciliation {
                    domain: domain(),
                    actual_peak_bytes: bytes,
                    actual_retained_bytes: bytes,
                    snapshot_after: snapshot(7 * GIB - bytes),
                }])
                .unwrap();
            lease
        };
        let resident = reconcile(0);
        assert!(reconcile(0).is_zero_growth_rebind_of(&resident));
        let growth = reconcile(4096);
        assert_eq!(growth.committed_bytes(&domain()), Some(4096));
        assert!(!growth.is_zero_growth_rebind_of(&resident));
    }

    #[test]
    fn zero_growth_residual_marker_does_not_require_new_domain_headroom() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: GIB,
        }));
        let mut residual = request(domain(), GIB / 4, 0, 0, "vulkan-unused-small-heap");
        residual.requires_reconciliation = true;
        let mut lease = broker.try_reserve_batch(vec![residual]).unwrap();

        lease
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: domain(),
                actual_peak_bytes: 0,
                actual_retained_bytes: 0,
                snapshot_after: snapshot(GIB / 4),
            }])
            .unwrap();

        assert_eq!(lease.committed_bytes(&domain()), Some(0));
        assert_eq!(broker.usage(&domain()).pending_bytes, 0);
        assert_eq!(broker.usage(&domain()).committed_bytes, 0);
        assert!(!broker.usage(&domain()).exclusive_pending);
    }

    #[test]
    fn nonzero_growth_on_small_domain_still_requires_headroom() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: GIB,
        }));
        let mut residual = request(domain(), GIB / 4, 0, 0, "vulkan-small-heap-growth");
        residual.requires_reconciliation = true;
        let mut lease = broker.try_reserve_batch(vec![residual]).unwrap();

        let error = lease
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: domain(),
                actual_peak_bytes: 1,
                actual_retained_bytes: 1,
                snapshot_after: snapshot(GIB / 4),
            }])
            .unwrap_err();

        assert!(matches!(
            error,
            MemoryPlanningError::PostAllocationBudgetExceeded { .. }
        ));
        assert!(lease.is_pending());
        assert!(broker.usage(&domain()).exclusive_pending);
    }

    #[test]
    fn zero_growth_still_rejects_unknown_post_allocation_observation() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: GIB,
        }));
        let mut residual = request(domain(), GIB / 4, 0, 0, "vulkan-unknown-small-heap");
        residual.requires_reconciliation = true;
        let mut lease = broker.try_reserve_batch(vec![residual]).unwrap();

        let error = lease
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: domain(),
                actual_peak_bytes: 0,
                actual_retained_bytes: 0,
                snapshot_after: DeviceMemorySnapshot {
                    confidence: MemoryObservationConfidence::Unknown,
                    ..snapshot(GIB / 4)
                },
            }])
            .unwrap_err();

        assert!(matches!(
            error,
            MemoryPlanningError::MemoryObservationUnavailable { .. }
        ));
        assert!(lease.is_pending());
        assert!(broker.usage(&domain()).exclusive_pending);
    }

    #[test]
    fn provisional_candidate_holds_domain_exclusive_until_reconciliation() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut private = request(domain(), 7 * GIB, 0, 0, "cuda-graph-private");
        private.requires_reconciliation = true;
        let engine = request(domain(), 7 * GIB, GIB, GIB, "scheduler-arena");
        let mut children = broker
            .try_reserve_partitioned(vec![vec![private], vec![engine]])
            .unwrap();
        let mut private = children.remove(0);
        let mut engine = children.remove(0);

        assert_eq!(broker.usage(&domain()).pending_bytes, GIB);
        assert!(broker.usage(&domain()).exclusive_pending);
        engine.commit_quoted().unwrap();
        assert_eq!(broker.usage(&domain()).committed_bytes, GIB);
        assert!(broker.usage(&domain()).exclusive_pending);

        let blocked = broker.try_reserve_batch(vec![request(
            domain(),
            6 * GIB,
            0,
            0,
            "second-session-zero-byte",
        )]);
        assert!(matches!(
            blocked,
            Err(MemoryPlanningError::DeviceDomainBusy { .. })
        ));

        // The provider did not prove an upper bound: the live graph-specific
        // high-water may exceed the zero estimate only because this candidate
        // has held the physical domain exclusively since admission.
        private
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: domain(),
                actual_peak_bytes: 2 * GIB,
                actual_retained_bytes: 2 * GIB,
                snapshot_after: snapshot(4 * GIB),
            }])
            .unwrap();
        assert!(!broker.usage(&domain()).exclusive_pending);
        assert_eq!(broker.usage(&domain()).committed_bytes, 3 * GIB);
    }

    #[test]
    fn nested_provisional_reservations_share_only_their_attempts_exclusive_gate() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let cohort = MemoryReservationCohortId::new(41);
        let mut outer_request = request(domain(), 7 * GIB, GIB, GIB / 2, "outer-host");
        outer_request.requires_reconciliation = true;
        let outer_request = outer_request.with_cohort_id(Some(cohort));
        let mut outer = broker.try_reserve_batch(vec![outer_request]).unwrap();

        let mut nested_request = request(domain(), 7 * GIB, GIB / 2, GIB / 4, "nested-native");
        nested_request.requires_reconciliation = true;
        let nested_request = nested_request.with_cohort_id(Some(cohort));
        let nested = broker.try_reserve_batch(vec![nested_request]).unwrap();
        assert_eq!(broker.usage(&domain()).pending_bytes, 3 * GIB / 2);
        assert!(broker.usage(&domain()).exclusive_pending);

        let unrelated = request(domain(), 7 * GIB, 0, 0, "unrelated")
            .with_cohort_id(Some(MemoryReservationCohortId::new(42)));
        assert!(matches!(
            broker.try_reserve_batch(vec![unrelated]),
            Err(MemoryPlanningError::DeviceDomainBusy { .. })
        ));

        outer
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: domain(),
                actual_peak_bytes: GIB,
                actual_retained_bytes: GIB / 2,
                snapshot_after: snapshot(6 * GIB),
            }])
            .unwrap();
        // The nested provisional owner still holds the cohort gate.
        assert!(broker.usage(&domain()).exclusive_pending);
        drop(nested);
        assert!(!broker.usage(&domain()).exclusive_pending);
    }

    #[test]
    fn pack_weight_buffer_is_the_only_gpu_copy_and_admits_when_one_fits() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let gpu = domain();
        let tensors = 6 * GIB;
        let mut jit = broker
            .try_reserve_batch(vec![request(
                gpu.clone(),
                7 * GIB,
                tensors,
                tensors,
                "pack-weight-buffer-chunk-0",
            )])
            .expect("one device copy must admit against an empty GPU ledger");
        assert_eq!(broker.usage(&gpu).pending_bytes, tensors);
        assert_eq!(broker.usage(&gpu).committed_bytes, 0);
        jit.commit_quoted().unwrap();
        assert_eq!(broker.usage(&gpu).pending_bytes, 0);
        assert_eq!(broker.usage(&gpu).committed_bytes, tensors);
        drop(jit);
        assert_eq!(broker.usage(&gpu), DeviceMemoryUsage::default());
    }

    #[test]
    fn unload_refunds_so_a_later_pack_sized_load_is_not_blocked() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let gpu = domain();
        let pack = 6 * GIB;
        let mut first = broker
            .try_reserve_batch(vec![request(
                gpu.clone(),
                7 * GIB,
                pack,
                pack,
                "pack-weight-buffer-chunk-0",
            )])
            .unwrap();
        first.commit_quoted().unwrap();
        drop(first);
        assert_eq!(broker.usage(&gpu), DeviceMemoryUsage::default());

        let reloaded = broker.try_reserve_batch(vec![request(
            gpu.clone(),
            7 * GIB,
            pack,
            pack,
            "pack-weight-buffer-chunk-0",
        )]);
        assert!(
            reloaded.is_ok(),
            "a later load must not see a ghost second charge after owners drop"
        );
        drop(reloaded);
        assert_eq!(broker.usage(&gpu), DeviceMemoryUsage::default());
    }

    #[test]
    fn pack_weight_buffer_footprint_is_a_real_allocation_not_an_envelope_draw() {
        let domain = domain();
        let footprints = AllocationFootprint::new(vec![MemoryClaim {
            resource_id: "pack-weight-buffer-chunk-0".to_string(),
            domain: domain.clone(),
            requested_bytes: GIB,
            incremental_peak_bytes: Some(GIB),
            incremental_retained_bytes: Some(GIB),
            confidence: QuoteConfidence::CommittedUpperBound,
            lifetime: AllocationLifetime::PackShared,
            phases: PhaseSet::ALL,
        }])
        .domain_footprints()
        .unwrap();
        let request = DomainReservationRequest::from_footprint(
            footprints.into_iter().next().unwrap(),
            snapshot(7 * GIB),
        );
        assert_eq!(request.domain, domain);
        assert_eq!(request.peak_bytes, GIB);
        assert_eq!(request.observed_peak_bytes, None);
    }

    #[test]
    fn mapping_envelope_admits_itself_when_live_free_is_below_pack_size() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let envelope = broker
            .open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(1, 4 * GIB),
                MemoryReservationCohortId::new(3),
                "candidate-activation-host-import".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .expect(
                "already-open mapping must admit on policy even when live free is below pack size",
            );
        let usage = broker.usage(&MemoryDomainKey::SystemMemory);
        assert_eq!(usage.pending_bytes, 4 * GIB);
        assert_eq!(usage.committed_bytes, 0);
        assert_eq!(
            broker.observed_pending_bytes(&MemoryDomainKey::SystemMemory),
            0,
            "already-open mapping must not consume observed remaining"
        );
        drop(envelope);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    fn host_state_admission_request(
        snap: DeviceMemorySnapshot,
        peak_bytes: u64,
        cohort_id: MemoryReservationCohortId,
        resource_id: &str,
    ) -> DomainReservationRequest {
        DomainReservationRequest {
            domain: MemoryDomainKey::SystemMemory,
            snapshot: snap,
            peak_bytes,
            retained_bytes: peak_bytes,
            observed_peak_bytes: None,
            requires_reconciliation: true,
            resource_id: resource_id.to_string(),
            cohort_id: Some(cohort_id),
        }
    }

    #[test]
    fn file_backed_policy_pending_does_not_starve_later_anonymous_host_allocation() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: 2 * GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let cohort = MemoryReservationCohortId::new(11);
        let _envelope = broker
            .open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(1, 5 * GIB),
                cohort,
                "candidate-activation-host-import".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .expect("file-backed mapping charges policy without live-free == pack size");
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            5 * GIB
        );
        assert_eq!(
            broker.observed_pending_bytes(&MemoryDomainKey::SystemMemory),
            0
        );
        let over_free = broker.try_reserve_batch(vec![host_state_admission_request(
            snap,
            3 * GIB,
            cohort,
            "anonymous-over-observed-free",
        )]);
        assert!(
            matches!(
                over_free,
                Err(MemoryPlanningError::DeviceBudgetExceeded { .. })
            ),
            "anonymous host allocations must still fail closed against live free"
        );
        let tiny = broker
            .try_reserve_batch(vec![host_state_admission_request(
                snap,
                4096,
                cohort,
                "firered-aed-encoder-runtime",
            )])
            .expect(
                "same-cohort host_state_admission must not be starved by a reclaimable pack mmap",
            );
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            5 * GIB + 4096
        );
        assert_eq!(
            broker.observed_pending_bytes(&MemoryDomainKey::SystemMemory),
            4096
        );
        drop(tiny);
        assert_eq!(
            broker.observed_pending_bytes(&MemoryDomainKey::SystemMemory),
            0
        );
        let second = broker.open_mapping_envelope(
            snap,
            MappingEnvelopeSource::for_test(2, 12 * GIB),
            MemoryReservationCohortId::new(12),
            "second-pack-host-import".to_string(),
            None,
            RuntimeOwnerPlacement::Unknown,
        );
        assert!(
            second.is_err(),
            "two distinct file-backed packs must still fail closed against the policy ceiling"
        );
    }

    #[test]
    fn already_open_file_backed_pending_does_not_starve_later_anonymous_host_allocation() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: 2 * GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let cohort = MemoryReservationCohortId::new(21);
        let mapping = DomainReservationRequest {
            domain: MemoryDomainKey::SystemMemory,
            snapshot: snap,
            peak_bytes: 5 * GIB,
            retained_bytes: 5 * GIB,
            observed_peak_bytes: None,
            requires_reconciliation: false,
            resource_id: "pack-weight-residency".to_string(),
            cohort_id: Some(cohort),
        }
        .already_open_file_backed();
        let mapping = broker
            .try_reserve_batch(vec![mapping])
            .expect("already-open file-backed residency charges policy, not live free");
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            5 * GIB
        );
        assert_eq!(
            broker.observed_pending_bytes(&MemoryDomainKey::SystemMemory),
            0
        );
        let tiny = broker
            .try_reserve_batch(vec![host_state_admission_request(
                snap,
                4096,
                cohort,
                "mimo-asr-runtime",
            )])
            .expect(
                "prepared-runtime counters must not be starved by already-open file-backed pending",
            );
        assert_eq!(
            broker.observed_pending_bytes(&MemoryDomainKey::SystemMemory),
            4096
        );
        drop(tiny);
        drop(mapping);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
        assert_eq!(
            broker.observed_pending_bytes(&MemoryDomainKey::SystemMemory),
            0
        );
    }

    #[test]
    fn same_cohort_file_backed_hold_does_not_crowd_out_later_graph_buffer() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 7_500,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: 16 * GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let cohort = MemoryReservationCohortId::new(31);
        let _envelope = broker
            .open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(1, 5 * GIB),
                cohort,
                "candidate-activation-host-import".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .unwrap();
        let mut weights = broker
            .try_reserve_batch(vec![DomainReservationRequest {
                domain: MemoryDomainKey::SystemMemory,
                snapshot: snap,
                peak_bytes: 6 * GIB,
                retained_bytes: 6 * GIB,
                observed_peak_bytes: None,
                requires_reconciliation: false,
                resource_id: "pack-weight-buffer".to_string(),
                cohort_id: Some(cohort),
            }])
            .expect("UMA weight copy must admit beside a same-cohort mapping hold");
        weights.commit_quoted().unwrap();
        let graph = broker.try_reserve_batch(vec![DomainReservationRequest {
            domain: MemoryDomainKey::SystemMemory,
            snapshot: snap,
            peak_bytes: 5 * GIB,
            retained_bytes: 5 * GIB,
            observed_peak_bytes: None,
            requires_reconciliation: false,
            resource_id: "direct-graph-buffer-chunk-0".to_string(),
            cohort_id: Some(cohort),
        }]);
        assert!(
            graph.is_ok(),
            "long-form graph buffers must not be crowded out by the same pack's reclaimable mmap hold"
        );
        drop(graph);
        let second = broker.open_mapping_envelope(
            snap,
            MappingEnvelopeSource::for_test(2, 8 * GIB),
            MemoryReservationCohortId::new(32),
            "second-pack-host-import".to_string(),
            None,
            RuntimeOwnerPlacement::Unknown,
        );
        assert!(
            second.is_err(),
            "a second pack must still see the first pack's mapping hold on the policy ledger"
        );
    }

    #[test]
    fn post_allocation_observed_check_ignores_file_backed_policy_pending() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: 2 * GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let cohort = MemoryReservationCohortId::new(41);
        let _envelope = broker
            .open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(1, 5 * GIB),
                cohort,
                "candidate-activation-host-import".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .unwrap();
        let mut tiny = broker
            .try_reserve_batch(vec![host_state_admission_request(
                snap,
                330_096,
                cohort,
                "ggml.loaded-weight-context",
            )])
            .expect("metadata reservation must admit against observed remaining");
        tiny.reconcile_and_commit(&[DomainMemoryReconciliation {
            domain: MemoryDomainKey::SystemMemory,
            actual_peak_bytes: 330_096,
            actual_retained_bytes: 330_096,
            snapshot_after: snap,
        }])
        .expect(
            "reuse-pass metadata reconcile must not treat a reclaimable pack mmap as live occupancy",
        );
    }

    #[test]
    fn mapping_envelope_does_not_cover_a_gpu_weight_buffer() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: 16 * GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let _envelope = broker
            .open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(1, 6 * GIB),
                MemoryReservationCohortId::new(1),
                "candidate-activation-host-import".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .expect("host mapping envelope");
        let gpu = domain();
        let jit = broker
            .try_reserve_batch(vec![request(
                gpu.clone(),
                7 * GIB,
                6 * GIB,
                6 * GIB,
                "pack-weight-buffer-chunk-0",
            )])
            .expect("GPU weight buffer must reserve its own device bytes");
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            6 * GIB
        );
        assert_eq!(broker.usage(&gpu).pending_bytes, 6 * GIB);
        drop(jit);
        assert_eq!(broker.usage(&gpu), DeviceMemoryUsage::default());
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            6 * GIB
        );
    }

    #[test]
    fn reactivation_racing_the_last_binding_keeps_one_charge_and_honors_quarantine() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            minimum_headroom_bytes: 0,
            maximum_owned_basis_points: 10_000,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: GIB,
            total_bytes: GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let host = MemoryDomainKey::SystemMemory;
        let bind = || {
            broker
                .acquire_pack_weight_residency(
                    PackWeightResidencyKey {
                        domain: host.clone(),
                        mapping_identity: PackWeightMappingIdentity::from_raw_for_test(17),
                    },
                    GIB,
                    snap,
                    None,
                )
                .unwrap()
                .0
        };
        let activate = || {
            broker.open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(17, GIB),
                MemoryReservationCohortId::new(19),
                "next-file".into(),
                None,
                RuntimeOwnerPlacement::HostNeutral,
            )
        };
        let gate = std::sync::Barrier::new(2);
        for _ in 0..32 {
            let bound = bind();
            let next = std::thread::scope(|scope| {
                let pending = scope.spawn(|| {
                    gate.wait();
                    activate().unwrap()
                });
                gate.wait();
                drop(bound);
                pending.join().unwrap()
            });
            let usage = broker.usage(&host);
            assert_eq!(usage.committed_bytes + usage.pending_bytes, GIB);
            drop(next);
            assert_eq!(broker.usage(&host), DeviceMemoryUsage::default());
        }

        let bound = bind();
        broker.lock_accounts().get_mut(&host).unwrap().quarantined = true;
        assert!(matches!(
            activate(),
            Err(MemoryPlanningError::DeviceQuarantined { .. })
        ));
        drop(bound);
        assert_eq!(broker.usage(&host).committed_bytes, 0);
    }

    #[test]
    fn same_cohort_mapping_envelope_is_shared_by_concurrent_activation_handles() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: 16 * GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let cohort = MemoryReservationCohortId::new(7);
        let first = broker
            .open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(1, 4 * GIB),
                cohort,
                "candidate-activation-host-import".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .expect("first envelope");
        let second = broker
            .open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(1, 4 * GIB),
                cohort,
                "candidate-activation-host-import".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .expect("same-cohort activation must join the open mapping");
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            4 * GIB,
            "one request cohort must not charge the mapping twice"
        );
        drop(first);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            4 * GIB,
            "the remaining handle still owns the forecast"
        );
        drop(second);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn overlapping_cohorts_rollback_only_the_last_mapping_forecast() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let domain = MemoryDomainKey::SystemMemory;
        let open = |id| {
            broker
                .open_mapping_envelope(
                    snapshot(8 * GIB),
                    MappingEnvelopeSource::for_test(9, GIB),
                    MemoryReservationCohortId::new(id),
                    "cold".into(),
                    None,
                    RuntimeOwnerPlacement::Unknown,
                )
                .unwrap()
        };
        let first = open(1);
        let second = open(2);
        let third = open(3);
        let fourth = open(4);
        drop((second, first, fourth));
        assert_eq!(broker.usage(&domain).pending_bytes, GIB);
        assert!(
            broker
                .try_consume_mapping_envelope(
                    PackWeightMappingIdentity::from_raw_for_test(9),
                    GIB,
                    Some(MemoryReservationCohortId::new(1)),
                    "stale".into()
                )
                .unwrap()
                .is_none()
        );
        drop(third);
        assert_eq!(broker.usage(&domain), DeviceMemoryUsage::default());
    }

    #[test]
    fn distinct_same_cohort_mappings_add_and_enforce_policy_capacity() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let snap = DeviceMemorySnapshot {
            free_bytes: 16 * GIB,
            total_bytes: 16 * GIB,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let cohort = MemoryReservationCohortId::new(71);
        let open = |identity, bytes| {
            broker.open_mapping_envelope(
                snap,
                MappingEnvelopeSource::for_test(identity, bytes),
                cohort,
                "same-stage-independent-mapping".to_string(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
        };
        let first = open(1, 7 * GIB).unwrap();
        let second = open(2, 7 * GIB).unwrap();
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            14 * GIB
        );
        assert!(matches!(
            open(3, 3 * GIB),
            Err(MemoryPlanningError::DeviceBudgetExceeded { .. })
        ));
        let shared = open(1, 7 * GIB).unwrap();
        assert!(matches!(
            open(1, 6 * GIB),
            Err(MemoryPlanningError::ReservationLedgerCorrupted { .. })
        ));
        drop(first);
        drop(second);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            7 * GIB
        );
        drop(shared);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn mapping_consumption_requires_exact_identity_and_size() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let cohort = MemoryReservationCohortId::new(72);
        let envelope = broker
            .open_mapping_envelope(
                snapshot(8 * GIB),
                MappingEnvelopeSource::for_test(1, GIB),
                cohort,
                "mapping".into(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .unwrap();
        let consume = |identity, bytes| {
            broker.try_consume_mapping_envelope(
                PackWeightMappingIdentity::from_raw_for_test(identity),
                bytes,
                Some(cohort),
                "residency".into(),
            )
        };
        assert!(consume(2, GIB).unwrap().is_none());
        assert!(matches!(
            consume(1, GIB / 2),
            Err(MemoryPlanningError::ReservationLedgerCorrupted { .. })
        ));
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            GIB
        );
        let residency = consume(1, GIB).unwrap().unwrap();
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            0
        );
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            GIB
        );
        assert!(consume(1, GIB).unwrap().is_none());
        drop(envelope);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).committed_bytes,
            GIB
        );
        drop(residency);
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn mapping_envelope_retains_real_mapping_until_last_handle_drops() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let mapping = Arc::new(
            memmap2::MmapMut::map_anon(4096)
                .unwrap()
                .make_read_only()
                .unwrap(),
        );
        let weak = Arc::downgrade(&mapping);
        let source = MappingEnvelopeSource::from_open_mapping(mapping);
        let cohort = MemoryReservationCohortId::new(73);
        let open = |source| {
            broker
                .open_mapping_envelope(
                    snapshot(8 * GIB),
                    source,
                    cohort,
                    "real-mapping".into(),
                    None,
                    RuntimeOwnerPlacement::Unknown,
                )
                .unwrap()
        };
        let first = open(source.clone());
        let second = open(source);
        drop(first);
        assert!(weak.upgrade().is_some());
        drop(second);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn two_gpu_weight_copies_fail_closed_when_they_exceed_the_card() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let gpu = domain();
        let pack = 6 * GIB;
        let first = broker
            .try_reserve_batch(vec![
                request(
                    gpu.clone(),
                    7 * GIB,
                    pack,
                    pack,
                    "pack-weight-buffer-chunk-0",
                )
                .with_cohort_id(Some(MemoryReservationCohortId::new(1))),
            ])
            .unwrap();
        let other = broker.try_reserve_batch(vec![
            request(
                gpu.clone(),
                7 * GIB,
                pack,
                pack,
                "pack-weight-buffer-chunk-0",
            )
            .with_cohort_id(Some(MemoryReservationCohortId::new(2))),
        ]);
        assert!(matches!(
            other,
            Err(MemoryPlanningError::DeviceBudgetExceeded { .. })
        ));
        assert_eq!(broker.usage(&gpu).pending_bytes, pack);
        drop(first);
    }

    #[test]
    fn one_atomic_reservation_cannot_mix_execution_cohorts() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let first = request(domain(), 7 * GIB, 1, 1, "first")
            .with_cohort_id(Some(MemoryReservationCohortId::new(1)));
        let second = request(MemoryDomainKey::SystemMemory, 7 * GIB, 1, 1, "second")
            .with_cohort_id(Some(MemoryReservationCohortId::new(2)));
        assert!(matches!(
            broker.try_reserve_batch(vec![first, second]),
            Err(MemoryPlanningError::MixedReservationCohorts)
        ));
        assert_eq!(broker.usage(&domain()), DeviceMemoryUsage::default());
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory),
            DeviceMemoryUsage::default()
        );
    }

    #[test]
    fn independent_host_activations_can_materialize_without_weakening_admission() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let host = MemoryDomainKey::SystemMemory;
        let first = MemoryReservationCohortId::new(41);
        let second = MemoryReservationCohortId::new(42);
        let mapping = broker
            .open_mapping_envelope(
                snapshot(8 * GIB),
                MappingEnvelopeSource::for_test(1, 2 * GIB),
                first,
                "opened ASR".into(),
                None,
                RuntimeOwnerPlacement::Unknown,
            )
            .unwrap();
        let row = |id, size, provisional| {
            let mut row = request(host.clone(), 8 * GIB, size, size, "session");
            row.cohort_id = Some(id);
            row.requires_reconciliation = provisional;
            row
        };
        let forecast = HostActivationForecast::new(
            broker
                .try_reserve_batch(vec![row(second, GIB, false)])
                .unwrap(),
        )
        .unwrap();
        assert_eq!(broker.usage(&host).pending_bytes, 3 * GIB);
        assert_eq!(broker.observed_pending_bytes(&host), GIB);
        // Both forecasts stay charged. Only one allocating cohort can reconcile.
        let mut owner = broker
            .try_reserve_batch(vec![row(first, GIB, true)])
            .unwrap();
        assert!(matches!(
            broker.try_reserve_batch(vec![row(second, GIB, true)]),
            Err(MemoryPlanningError::DeviceDomainBusy { .. })
        ));
        assert!(matches!(
            owner.reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: host.clone(),
                actual_peak_bytes: GIB,
                actual_retained_bytes: GIB,
                snapshot_after: snapshot(GIB - 1),
            }]),
            Err(MemoryPlanningError::PostAllocationBudgetExceeded { .. })
        ));
        drop(owner);
        assert!(matches!(
            broker.try_reserve_batch(vec![row(second, 6 * GIB, true)]),
            Err(MemoryPlanningError::DeviceBudgetExceeded { .. })
        ));
        let mut other = broker
            .try_reserve_batch(vec![row(second, GIB, true)])
            .unwrap();
        other
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: host.clone(),
                actual_peak_bytes: GIB,
                actual_retained_bytes: GIB,
                snapshot_after: snapshot(6 * GIB),
            }])
            .unwrap();
        assert_eq!(broker.usage(&host).committed_bytes, GIB);
        // An ordinary pending allocation remains a blocker even when its
        // observed contribution is zero. Only broker-issued forecasts are exempt.
        let mut pending = row(second, GIB, false);
        pending.observed_peak_bytes = Some(0);
        let pending = broker.try_reserve_batch(vec![pending]).unwrap();
        assert!(matches!(
            broker.try_reserve_batch(vec![row(first, GIB, true)]),
            Err(MemoryPlanningError::DeviceDomainBusy { .. })
        ));
        drop((pending, other, forecast, mapping));
        assert_eq!(broker.usage(&host), DeviceMemoryUsage::default());
        assert!(broker.lock_accounts()[&host].host_forecasts.is_empty());
    }

    #[test]
    fn overlapping_declared_forecasts_release_independently_and_quarantine() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let host = MemoryDomainKey::SystemMemory;
        let hold = |id| {
            let mut row = request(host.clone(), 7 * GIB, GIB, GIB, "embedded");
            row.cohort_id = Some(MemoryReservationCohortId::new(id));
            HostActivationForecast::new(broker.try_reserve_batch(vec![row]).unwrap()).unwrap()
        };
        let (a, b, mut c) = (hold(1), hold(1), hold(2));
        let mut req = request(host.clone(), 7 * GIB, GIB, GIB, "allocate");
        req.requires_reconciliation = true;
        req.cohort_id = Some(MemoryReservationCohortId::new(2));
        drop(a);
        drop(broker.try_reserve_batch(vec![req]).unwrap());
        drop(b);
        c.quarantine();
        drop(c);
        let usage = broker.usage(&host);
        assert_eq!(usage.pending_bytes, 0);
        assert_eq!(usage.unreclaimable_bytes, GIB);
        // Host memory keeps the lost capacity charged without quarantining
        // the whole process. Only dedicated-device failures close the device.
        assert!(!usage.quarantined);
        assert!(broker.lock_accounts()[&host].host_forecasts.is_empty());
        drop(hold(3));
        assert_eq!(broker.usage(&host), usage);
    }

    #[test]
    fn provisional_candidate_cannot_enter_behind_existing_pending_work() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let exact = broker
            .try_reserve_batch(vec![request(
                domain(),
                7 * GIB,
                GIB,
                GIB,
                "already-pending",
            )])
            .unwrap();
        let mut provisional = request(domain(), 7 * GIB, 0, 0, "provisional");
        provisional.requires_reconciliation = true;
        assert!(matches!(
            broker.try_reserve_batch(vec![provisional]),
            Err(MemoryPlanningError::DeviceDomainBusy { .. })
        ));
        drop(exact);
    }

    #[test]
    fn concurrent_provisional_candidates_cannot_both_enter_one_domain() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let start = Arc::new(std::sync::Barrier::new(2));
        let finish = Arc::new(std::sync::Barrier::new(2));
        let mut workers = Vec::new();
        for index in 0..2 {
            let broker = Arc::clone(&broker);
            let start = Arc::clone(&start);
            let finish = Arc::clone(&finish);
            workers.push(std::thread::spawn(move || {
                let mut provisional =
                    request(domain(), 7 * GIB, 0, 0, &format!("provisional-{index}"));
                provisional.requires_reconciliation = true;
                start.wait();
                let result = broker.try_reserve_batch(vec![provisional]);
                // Keep the winning gate live until the losing attempt has
                // returned, so scheduling order cannot turn this into two
                // sequentially-successful admissions.
                finish.wait();
                match result {
                    Ok(_lease) => true,
                    Err(MemoryPlanningError::DeviceDomainBusy { .. }) => false,
                    Err(error) => panic!("unexpected concurrent admission error: {error}"),
                }
            }));
        }
        let outcomes = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(outcomes.iter().filter(|outcome| **outcome).count(), 1);
        assert_eq!(broker.usage(&domain()).pending_bytes, 0);
        assert!(!broker.usage(&domain()).exclusive_pending);
    }

    #[test]
    fn partitioned_candidate_admission_is_atomic_and_children_refund_only_their_owner() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: GIB,
        }));
        let rejected = broker.try_reserve_partitioned(vec![
            vec![request(domain(), 7 * GIB, 4 * GIB, 4 * GIB, "private")],
            vec![request(domain(), 7 * GIB, 4 * GIB, 4 * GIB, "engine")],
        ]);
        assert!(matches!(
            rejected,
            Err(MemoryPlanningError::DeviceBudgetExceeded { .. })
        ));
        assert_eq!(broker.usage(&domain()).pending_bytes, 0);

        let mut children = broker
            .try_reserve_partitioned(vec![
                vec![request(domain(), 7 * GIB, GIB, GIB, "private")],
                vec![request(domain(), 7 * GIB, 2 * GIB, 2 * GIB, "engine")],
            ])
            .unwrap();
        let mut private = children.remove(0);
        let engine = children.remove(0);
        assert_eq!(broker.usage(&domain()).pending_bytes, 3 * GIB);
        private.commit_quoted().unwrap();
        assert_eq!(broker.usage(&domain()).pending_bytes, 2 * GIB);
        assert_eq!(broker.usage(&domain()).committed_bytes, GIB);
        drop(private);
        // Dropping the private owner refunds only its child; the scheduler
        // child's independently-owned pending bytes remain reserved.
        assert_eq!(broker.usage(&domain()).pending_bytes, 2 * GIB);
        assert_eq!(broker.usage(&domain()).committed_bytes, 0);
        drop(engine);
        assert_eq!(broker.usage(&domain()).pending_bytes, 0);
    }

    #[test]
    fn fresh_quote_rebind_cannot_expand_an_atomically_admitted_child() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let mut child = broker
            .try_reserve_batch(vec![request(
                domain(),
                8 * GIB,
                2 * GIB,
                GIB,
                "scheduler-before-private",
            )])
            .unwrap();

        child
            .rebind_quote(&[request(
                domain(),
                7 * GIB,
                GIB,
                GIB / 2,
                "scheduler-after-private",
            )])
            .unwrap();
        // Rebinding replaces the quote token/shape but never refunds capacity
        // early: the original candidate-level peak remains pending until the
        // child commits or drops.
        assert_eq!(broker.usage(&domain()).pending_bytes, 2 * GIB);
        child.commit_quoted().unwrap();
        assert_eq!(broker.usage(&domain()).committed_bytes, GIB / 2);

        let mut expanding = broker
            .try_reserve_batch(vec![request(
                domain(),
                7 * GIB,
                GIB,
                GIB,
                "scheduler-original",
            )])
            .unwrap();
        let error = expanding
            .rebind_quote(&[request(
                domain(),
                7 * GIB,
                2 * GIB,
                GIB,
                "scheduler-expanded",
            )])
            .unwrap_err();
        assert!(matches!(
            error,
            MemoryPlanningError::ReboundQuoteExceedsReservation { .. }
        ));
        assert_eq!(expanding.reserved_peak_bytes(&domain()), Some(GIB));
    }

    #[test]
    fn over_budget_reconciliation_stays_pending_until_owner_teardown() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: GIB,
        }));
        let mut provisional = request(domain(), 7 * GIB, GIB, GIB / 2, "driver-private");
        provisional.requires_reconciliation = true;
        let mut lease = broker.try_reserve_batch(vec![provisional]).unwrap();
        let error = lease
            .reconcile_and_commit(&[DomainMemoryReconciliation {
                domain: domain(),
                actual_peak_bytes: 2 * GIB,
                actual_retained_bytes: 2 * GIB,
                snapshot_after: snapshot(GIB / 2),
            }])
            .unwrap_err();
        assert!(matches!(
            error,
            MemoryPlanningError::PostAllocationBudgetExceeded { .. }
        ));
        assert!(lease.is_pending());
        assert_eq!(broker.usage(&domain()).pending_bytes, GIB);
        drop(lease);
        assert_eq!(broker.usage(&domain()).pending_bytes, 0);
    }

    #[test]
    fn quarantine_never_refunds_an_unreclaimable_native_allocation() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut lease = broker
            .try_reserve_batch(vec![request(
                domain(),
                7 * GIB,
                GIB,
                GIB,
                "poisoned-backend",
            )])
            .unwrap();
        lease.commit_quoted().unwrap();
        lease.quarantine();
        drop(lease);
        let usage = broker.usage(&domain());
        assert_eq!(usage.committed_bytes, 0);
        assert_eq!(usage.unreclaimable_bytes, GIB);
        assert!(usage.quarantined);
        let recovered = broker
            .try_reserve_batch(vec![request(domain(), 7 * GIB, 1, 1, "next")])
            .expect(
                "a later healthy DedicatedDevice snapshot recovers the device-failure quarantine",
            );
        assert!(!broker.usage(&domain()).quarantined);
        assert_eq!(broker.usage(&domain()).unreclaimable_bytes, 0);
        drop(recovered);
    }

    #[test]
    fn dedicated_device_failure_quarantine_stays_closed_when_heap_is_exhausted() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut lease = broker
            .try_reserve_batch(vec![request(
                domain(),
                7 * GIB,
                GIB,
                GIB,
                "poisoned-backend",
            )])
            .unwrap();
        lease.commit_quoted().unwrap();
        lease.quarantine();
        drop(lease);
        assert!(matches!(
            broker.try_reserve_batch(vec![request(domain(), 0, 1, 1, "next")]),
            Err(MemoryPlanningError::DeviceQuarantined { .. })
        ));
        assert!(broker.usage(&domain()).quarantined);
    }

    #[test]
    fn unified_backend_quarantine_charges_bytes_without_disabling_cpu_memory() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut lease = broker
            .try_reserve_batch(vec![request(
                MemoryDomainKey::SystemMemory,
                7 * GIB,
                GIB,
                GIB,
                "poisoned-unified-backend",
            )])
            .unwrap();
        lease.commit_quoted().unwrap();
        lease.quarantine();
        drop(lease);

        let usage = broker.usage(&MemoryDomainKey::SystemMemory);
        assert_eq!(usage.committed_bytes, 0);
        assert_eq!(usage.unreclaimable_bytes, GIB);
        assert!(!usage.quarantined);

        let cpu = broker
            .try_reserve_batch(vec![request(
                MemoryDomainKey::SystemMemory,
                7 * GIB,
                GIB,
                GIB,
                "cpu-fallback",
            )])
            .expect("CPU may use the remaining system-memory budget");
        assert_eq!(
            broker.usage(&MemoryDomainKey::SystemMemory).pending_bytes,
            GIB
        );
        drop(cpu);
    }

    #[test]
    fn pending_release_corruption_quarantines_instead_of_saturating() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let lease = broker
            .try_reserve_batch(vec![request(domain(), 7 * GIB, GIB, GIB, "pending")])
            .unwrap();
        broker
            .lock_accounts()
            .get_mut(&domain())
            .expect("domain account")
            .pending_bytes = 0;

        drop(lease);
        let usage = broker.usage(&domain());
        assert!(usage.quarantined);
        assert!(matches!(
            broker.try_reserve_batch(vec![request(domain(), 7 * GIB, 1, 1, "next")]),
            Err(MemoryPlanningError::DeviceQuarantined { .. })
        ));
    }

    #[test]
    fn corrupt_cohort_ledger_cannot_be_committed_or_reused() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut lease = broker
            .try_reserve_batch(vec![request(domain(), 7 * GIB, GIB, GIB, "pending")])
            .unwrap();
        broker
            .lock_accounts()
            .get_mut(&domain())
            .expect("domain account")
            .pending_bytes_by_cohort
            .clear();

        assert!(matches!(
            lease.commit_quoted(),
            Err(MemoryPlanningError::ReservationLedgerCorrupted { .. })
        ));
        assert!(lease.is_pending());
        assert!(broker.usage(&domain()).quarantined);
        assert!(matches!(
            broker.try_reserve_batch(vec![request(domain(), 7 * GIB, 1, 1, "next")]),
            Err(MemoryPlanningError::DeviceQuarantined { .. })
        ));
    }

    #[test]
    fn committed_release_corruption_quarantines_instead_of_saturating() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy::default()));
        let mut lease = broker
            .try_reserve_batch(vec![request(domain(), 7 * GIB, GIB, GIB, "committed")])
            .unwrap();
        lease.commit_quoted().unwrap();
        broker
            .lock_accounts()
            .get_mut(&domain())
            .expect("domain account")
            .committed_bytes = 0;

        drop(lease);
        assert!(broker.usage(&domain()).quarantined);
    }

    #[test]
    fn receipt_lifecycle_mirrors_commit_quarantine_and_release_without_changing_ledger() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let collector = RuntimeReceiptCollector::new_for_test(
            crate::models::native_execution_services::NativeExecutionScopeId::next(),
            64,
        )
        .unwrap();
        let scope_id = collector.snapshot().scope_id;
        let lane = collector
            .lane_projection(
                crate::device::execution_route::ExecutionProvider::Cpu,
                "CPU",
                crate::device::execution_policy::ExecutionPlacement::CpuOnly,
                crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
            )
            .unwrap();
        let placement = RuntimeOwnerPlacement::LaneBound(lane);
        let receipt_domain = MemoryDomainKey::SystemMemory;
        let mut lease = broker
            .try_reserve_batch_for_scope_and_placement(
                vec![request(
                    receipt_domain.clone(),
                    7 * GIB,
                    GIB,
                    GIB / 2,
                    "native-hook",
                )],
                Some(scope_id),
                placement,
            )
            .unwrap();
        let owner = collector
            .owner_descriptor("native-memory-test", None, Some("native-hook"), Some(lane))
            .unwrap();
        let resource = collector
            .resource_descriptor(
                "native-memory-domain",
                &receipt_domain,
                GIB,
                GIB,
                GIB / 2,
                QuoteConfidence::CommittedUpperBound,
                Some(MemoryObservationConfidence::DeviceSnapshot),
            )
            .unwrap();
        lease.attach_receipt(
            collector.clone(),
            owner,
            vec![(receipt_domain.clone(), resource)],
        );
        assert_eq!(
            collector.snapshot().live_owners[0]
                .resources
                .values()
                .next()
                .unwrap()
                .state,
            RuntimeResourceState::Reserved
        );
        lease.commit_quoted().unwrap();
        assert_eq!(
            collector.snapshot().live_owners[0]
                .resources
                .values()
                .next()
                .unwrap()
                .state,
            RuntimeResourceState::Committed
        );
        assert_eq!(broker.usage(&receipt_domain).committed_bytes, GIB / 2);
        assert_eq!(
            collector.reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        lease.quarantine();
        assert_eq!(
            collector.snapshot().live_owners[0]
                .resources
                .values()
                .next()
                .unwrap()
                .state,
            RuntimeResourceState::Quarantined
        );
        drop(lease);
        assert_eq!(broker.usage(&receipt_domain).unreclaimable_bytes, GIB / 2);
        assert_eq!(collector.summary().live_owner_count, 1);
        assert_eq!(
            collector.reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
    }

    #[test]
    fn unavailable_receipts_are_a_no_op_and_never_block_admission() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let unavailable = RuntimeReceiptCollector::new_with_entropy_failure_for_test(
            crate::models::native_execution_services::NativeExecutionScopeId::next(),
        );
        let available = RuntimeReceiptCollector::new_for_test(
            crate::models::native_execution_services::NativeExecutionScopeId::next(),
            8,
        )
        .unwrap();
        let owner = available
            .owner_descriptor("unavailable", None, None, None)
            .unwrap();
        let mut lease = broker
            .try_reserve_batch(vec![request(
                domain(),
                7 * GIB,
                1,
                1,
                "receipt-unavailable",
            )])
            .unwrap();
        lease.attach_receipt(unavailable.clone(), owner, Vec::new());
        assert_eq!(unavailable.summary().live_owner_count, 0);
        assert_eq!(broker.usage(&domain()).pending_bytes, 1);
        drop(lease);
        assert_eq!(broker.usage(&domain()), DeviceMemoryUsage::default());
    }

    #[test]
    fn committed_lease_receipts_cover_the_broker_ledger_including_incident_totals() {
        const INCIDENT_COMMITTED: u64 = 11_488_973_972;
        const INCIDENT_REQUESTED: u64 = 5_092_073_216;
        const INCIDENT_TOTAL: u64 = 15_406_611_046;
        const INCIDENT_OBSERVED_FREE: u64 = 4_461_342_720;
        const INCIDENT_POLICY_REMAINDER: u64 = 3_917_637_074;

        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let collector = RuntimeReceiptCollector::new_for_test(
            crate::models::native_execution_services::NativeExecutionScopeId::next(),
            64,
        )
        .unwrap();
        let system = MemoryDomainKey::SystemMemory;
        let scope_id = collector.snapshot().scope_id;
        let lane = collector
            .lane_projection(
                crate::device::execution_route::ExecutionProvider::Cpu,
                "cpu0",
                crate::device::execution_policy::ExecutionPlacement::CpuOnly,
                crate::ggml_runtime::GgmlCpuGraphBackend::Cpu,
            )
            .unwrap();
        let mut lease = broker
            .try_reserve_batch_for_scope_and_placement(
                vec![DomainReservationRequest {
                    domain: system.clone(),
                    snapshot: DeviceMemorySnapshot {
                        free_bytes: INCIDENT_TOTAL,
                        total_bytes: INCIDENT_TOTAL,
                        confidence: MemoryObservationConfidence::DeviceSnapshot,
                    },
                    peak_bytes: INCIDENT_COMMITTED,
                    retained_bytes: INCIDENT_COMMITTED,
                    observed_peak_bytes: None,
                    requires_reconciliation: false,
                    resource_id: "incident-committed-owners".to_string(),
                    cohort_id: None,
                }],
                Some(scope_id),
                RuntimeOwnerPlacement::LaneBound(lane),
            )
            .unwrap();
        let owner = collector
            .owner_descriptor(
                "firered-llm-encoder",
                Some("sha256:incident-pack"),
                Some("pack-weight-buffer"),
                Some(lane),
            )
            .unwrap();
        let resource = collector
            .resource_descriptor(
                "pack-weight-buffer",
                &system,
                INCIDENT_COMMITTED,
                INCIDENT_COMMITTED,
                INCIDENT_COMMITTED,
                QuoteConfidence::CommittedUpperBound,
                Some(MemoryObservationConfidence::DeviceSnapshot),
            )
            .unwrap();
        lease.attach_receipt(collector.clone(), owner, vec![(system.clone(), resource)]);
        lease.commit_quoted().unwrap();

        let snapshot = collector.snapshot();
        assert_eq!(snapshot.live_owners.len(), 1);
        let live = &snapshot.live_owners[0];
        assert!(live.descriptor.content.is_some());
        assert!(matches!(
            live.descriptor.placement,
            crate::models::runtime_receipts::RuntimeOwnerPlacement::LaneBound(_)
        ));
        let resource = live.resources.values().next().unwrap();
        assert_eq!(resource.state, RuntimeResourceState::Committed);
        assert_eq!(
            resource.descriptor.retained,
            RuntimeReceiptMetric::Known(INCIDENT_COMMITTED)
        );
        assert_eq!(broker.usage(&system).committed_bytes, INCIDENT_COMMITTED);
        assert_eq!(
            collector.reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );

        let rejected = broker.try_reserve_batch(vec![DomainReservationRequest {
            domain: system.clone(),
            snapshot: DeviceMemorySnapshot {
                free_bytes: INCIDENT_OBSERVED_FREE,
                total_bytes: INCIDENT_TOTAL,
                confidence: MemoryObservationConfidence::DeviceSnapshot,
            },
            peak_bytes: INCIDENT_REQUESTED,
            retained_bytes: INCIDENT_REQUESTED,
            observed_peak_bytes: None,
            requires_reconciliation: false,
            resource_id: "pack-weight-buffer-chunk-0".to_string(),
            cohort_id: None,
        }]);
        match rejected {
            Err(MemoryPlanningError::DeviceBudgetExceeded {
                requested_bytes,
                committed_bytes,
                available_bytes,
                ..
            }) => {
                assert_eq!(requested_bytes, INCIDENT_REQUESTED);
                assert_eq!(committed_bytes, INCIDENT_COMMITTED);
                assert_eq!(available_bytes, INCIDENT_POLICY_REMAINDER);
                const {
                    assert!(INCIDENT_REQUESTED > INCIDENT_POLICY_REMAINDER);
                    assert!(INCIDENT_REQUESTED > INCIDENT_OBSERVED_FREE);
                }
            }
            other => panic!("incident arithmetic must fail closed, got {other:?}"),
        }
        assert_eq!(
            collector.reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
        drop(lease);
        assert_eq!(
            collector.reconcile_live_leases(&broker),
            crate::models::runtime_receipts::LeaseReceiptShadow::Matched
        );
    }

    #[test]
    fn scoped_placement_ledger_tracks_commit_refund_and_quarantine() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let collector = RuntimeReceiptCollector::new_for_test(
            crate::models::native_execution_services::NativeExecutionScopeId::next(),
            32,
        )
        .unwrap();
        let scope_id = collector.snapshot().scope_id;
        let lane = collector
            .lane_projection(
                crate::device::execution_route::ExecutionProvider::Cuda,
                "cuda:0",
                crate::device::execution_policy::ExecutionPlacement::FullDevice,
                crate::ggml_runtime::GgmlCpuGraphBackend::Gpu,
            )
            .unwrap();
        let placement = RuntimeOwnerPlacement::LaneBound(lane);
        let key = (MemoryDomainKey::SystemMemory, placement);

        let mut committed = broker
            .try_reserve_batch_for_scope_and_placement(
                vec![request(
                    MemoryDomainKey::SystemMemory,
                    8 * GIB,
                    64,
                    32,
                    "placement-commit",
                )],
                Some(scope_id),
                placement,
            )
            .unwrap();
        assert_eq!(
            broker
                .ledger_snapshot_for_scope_by_placement(scope_id)
                .get(&key)
                .unwrap()
                .pending_bytes,
            64
        );
        committed.commit_quoted().unwrap();
        let usage = broker.ledger_snapshot_for_scope_by_placement(scope_id)[&key];
        assert_eq!(usage.pending_bytes, 0);
        assert_eq!(usage.committed_bytes, 32);
        drop(committed);
        let usage = broker.ledger_snapshot_for_scope_by_placement(scope_id)[&key];
        assert_eq!(usage.pending_bytes, 0);
        assert_eq!(usage.committed_bytes, 0);
        assert_eq!(usage.unreclaimable_bytes, 0);

        let mut quarantined = broker
            .try_reserve_batch_for_scope_and_placement(
                vec![request(
                    MemoryDomainKey::SystemMemory,
                    8 * GIB,
                    64,
                    32,
                    "placement-quarantine",
                )],
                Some(scope_id),
                placement,
            )
            .unwrap();
        quarantined.commit_quoted().unwrap();
        quarantined.quarantine();
        let usage = broker.ledger_snapshot_for_scope_by_placement(scope_id)[&key];
        assert_eq!(usage.pending_bytes, 0);
        assert_eq!(usage.committed_bytes, 0);
        assert_eq!(usage.unreclaimable_bytes, 32);
        drop(quarantined);
        assert_eq!(
            broker.ledger_snapshot_for_scope_by_placement(scope_id)[&key].unreclaimable_bytes,
            32
        );
    }

    #[test]
    fn reservation_diagnostics_never_borrow_another_scope_or_lanes_bytes() {
        let broker = Arc::new(DeviceMemoryBrokerSet::new(DeviceMemoryPolicy {
            maximum_owned_basis_points: 10_000,
            minimum_headroom_bytes: 0,
        }));
        let first = RuntimeReceiptCollector::new_for_test(
            crate::models::native_execution_services::NativeExecutionScopeId::next(),
            8,
        )
        .unwrap();
        let second = RuntimeReceiptCollector::new_for_test(
            crate::models::native_execution_services::NativeExecutionScopeId::next(),
            8,
        )
        .unwrap();
        let first_lane = first
            .lane_projection(
                crate::device::execution_route::ExecutionProvider::Cuda,
                "cuda:0",
                crate::device::execution_policy::ExecutionPlacement::FullDevice,
                crate::ggml_runtime::GgmlCpuGraphBackend::Gpu,
            )
            .unwrap();
        let second_lane = second
            .lane_projection(
                crate::device::execution_route::ExecutionProvider::Vulkan,
                "vulkan:0",
                crate::device::execution_policy::ExecutionPlacement::FullDevice,
                crate::ggml_runtime::GgmlCpuGraphBackend::Gpu,
            )
            .unwrap();
        let domain = MemoryDomainKey::SystemMemory;
        let mut first_lease = broker
            .try_reserve_batch_for_scope_and_placement(
                vec![request(domain.clone(), 8 * GIB, 10, 10, "first")],
                Some(first.snapshot().scope_id),
                RuntimeOwnerPlacement::LaneBound(first_lane),
            )
            .unwrap();
        let mut second_lease = broker
            .try_reserve_batch_for_scope_and_placement(
                vec![request(domain.clone(), 8 * GIB, 20, 20, "second")],
                Some(second.snapshot().scope_id),
                RuntimeOwnerPlacement::LaneBound(second_lane),
            )
            .unwrap();
        first_lease.commit_quoted().unwrap();
        second_lease.commit_quoted().unwrap();

        assert_eq!(broker.usage(&domain).committed_bytes, 30);
        assert_eq!(first_lease.domain_usage(&domain).committed_bytes, 10);
        assert_eq!(second_lease.domain_usage(&domain).committed_bytes, 20);
    }

    #[test]
    fn impossible_free_snapshot_is_clamped_to_total() {
        let normalized = DeviceMemorySnapshot {
            free_bytes: u64::MAX,
            total_bytes: 8 * GIB,
            confidence: MemoryObservationConfidence::WorkingSetBudget,
        }
        .normalized()
        .unwrap();
        assert_eq!(normalized.free_bytes, normalized.total_bytes);
    }
}
