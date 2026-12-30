//! Hands-off: single-responsibility ggml graph transcription runtime, guarded
//! by golden/parity tests. Do not split this module for "tidiness" -- the
//! tensor wiring is validated as a whole and refactoring here risks silent
//! numeric drift.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap, HashSet},
    ffi::{CStr, c_int, c_void},
    marker::PhantomData,
    path::Path,
    ptr::{self, NonNull},
    rc::{Rc, Weak},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use memmap2::Mmap;
use thiserror::Error;

use super::backend_memory::{
    BackendFailureDisposition, BackendMemoryAbi, BackendMemoryAbiError, BackendReleaseProof,
    BackendTerminalIdentity, BackendTerminalOutcome, BackendTerminalStatusClass,
    SchedulerMemoryPlan,
};
use super::backend_memory_admission::{
    NativeBackendPrivateMemoryError, NativeBackendPrivateMemoryLease, NativeEngineCommitFailure,
    NativeMemoryAdmissionError, NativeMemoryAdmissionPlan, NativeMemoryAllocation,
    NativeMemoryAllocationError, NativeMemoryClaimSemantics, NativeMemoryOwner,
    NativeOwnerAttachedMemoryError, NativeOwnerAttachedMemoryLease, NativeQuotedBackendGroup,
    NativeRequestClass,
};
use super::ffi;
use super::{
    GgmlBackendKind, GgmlRuntimeError, GgmlRuntimeSource, GgufTensorDataReader,
    GgufWeightTensorPayload, ensure_backends_loaded, ggml_available_devices,
};

// Not part of `ffi.rs`: that file is hashed into the host ABI fingerprint.
// Persistent-only CUDA/HIP capture is an internal cgraph flag.
unsafe extern "C" {
    fn ggml_graph_set_capture_allowed(cgraph: *mut c_void, allowed: bool);
    fn ggml_graph_capture_allowed(cgraph: *mut c_void) -> bool;
}

// Not part of `ffi.rs`: that file is hashed into the host ABI fingerprint.
// Source-precision selection is only read by the Apple Metal backend, which is
// statically linked on macOS; the neutral Windows host must not include it.
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn ggml_prec_set_src(a: ffi::GgmlTensorRaw, prec: c_int, idx: c_int) -> bool;
}
use crate::device::execution_policy::{ExecutionCandidateFailure, ExecutionPlacement};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::device::{
    execution_memory::{
        AllocationLifetime, DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
        MemoryPlanningError, PhaseSet, PhysicalDeviceKey,
    },
    execution_route::{
        ExecutionProvider, ExecutionRouteCacheKey, ExecutionRouteError, ExecutionRouteRequest,
        ResolvedExecutionRoute, RouteDeviceKind, enumerate_compute_devices_from_ggml,
        ranked_preferred_accelerated_devices, resolve_execution_route,
    },
};
const F32_WIDTH_BYTES: usize = std::mem::size_of::<f32>();
const F16_WIDTH_BYTES: usize = std::mem::size_of::<u16>();
const I32_WIDTH_BYTES: usize = std::mem::size_of::<i32>();
const DEFAULT_CONTEXT_BYTES: usize = 1024 * 1024;
const DEFAULT_GRAPH_SIZE: usize = 4096;
static NEXT_EXECUTION_GRAPH_ID: AtomicU64 = AtomicU64::new(1);
const GGML_LSTM_SEQ_MAX_HIDDEN: usize = 256;

unsafe extern "C" {
    #[link_name = "ggml_backend_buft_get_max_size"]
    fn openasr_ggml_backend_buft_get_max_size(buft: ffi::GgmlBackendBufferTypeRaw) -> usize;
    #[link_name = "ggml_backend_buft_get_alloc_size"]
    fn openasr_ggml_backend_buft_get_alloc_size(
        buft: ffi::GgmlBackendBufferTypeRaw,
        tensor: ffi::GgmlTensorRaw,
    ) -> usize;
}

mod backend;
mod capabilities;
mod config;
mod decode_plan;
mod execute;
mod lifecycle;
mod memory;
mod ops;
mod outputs;
mod runner;
mod scheduler;
mod tensor;
#[cfg(test)]
mod tests;
mod weights;

use backend::GgmlBackendGuard;
#[cfg(test)]
use backend::backend_name;
#[cfg(test)]
use backend::{
    CachedBackendDeviceKey, CachedBackendKey, THREAD_CAPTURE_UNSUPPORTED_BACKEND_ADDRS,
    backend_device_present, ensure_backend_device_present,
    execution_provider_from_borrowed_backend_name, is_backend_poisoned,
    mark_backend_poisoned_sticky,
};
#[cfg(test)]
use capabilities::{
    GPU_PROBE_NEGATIVE_TTL, GpuProbeCache, GpuProbeOutcome, GpuProbeState,
    METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS, backend_satisfies_execution_placement,
    flash_attn_ext_head_dim_supported_on_backend, gpu_probe_failed_log_message,
    gpu_probe_log_message, native_argmax_first_op_supported_for_name,
    resolve_native_gqa_capability, runtime_gpu_is_available, scheduler_allows_cpu_participants,
};
pub(crate) use capabilities::{GgmlBackendCapabilities, GgmlNativeGqaCapability};
use config::CpuThreadBudget;
pub use config::{
    AutoGpuPolicy, GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphThreadingWorkload,
    RequestBackendOverrideGuard, RequestBackendPreference, install_request_backend_override,
    request_backend_override, resolve_request_execution_route,
};
#[cfg(test)]
use config::{GGML_DEFAULT_N_THREADS, GGML_MAX_N_THREADS, GgmlCpuGraphCpuAcceleratorPolicy};
pub use decode_plan::{
    GgmlDecodeLogitsConsumers, GgmlDecodeOutputContract, GgmlDecodeOutputPlan, GgmlDecodeReuseMode,
    GgmlRequestOutputRequirement, ResolvedFamilyRuntimeInput,
};
#[cfg(test)]
use decode_plan::{
    GgmlLaneDecodeEvidence, GgmlLaneEvidence, GgmlLaneReuseEvidence,
    lane_decode_evidence_for_backend_capabilities, native_first_max_compact_is_proven,
    plan_decode_output,
};
pub(crate) use decode_plan::{
    exact_discrete_gpu_unified_owner_is_proven, proven_discrete_gpu_provider,
    provider_decode_reuse_policy,
};
#[cfg(test)]
use execute::{
    TEST_TENSOR_READBACK_STATUS_DELAY, force_copied_weight_binding, map_compute_status,
    openasr_ggml_abort_trampoline, validate_graph_cancel_capability,
};
#[cfg(test)]
pub(crate) use execute::{
    install_test_graph_compute_status_override, install_test_tensor_readback_status_override,
    reset_test_compute_gate_attempt_count, reset_test_native_graph_submission_count,
    reset_test_tensor_readback_count, test_compute_gate_attempt_count,
    test_native_graph_submission_count, test_tensor_readback_count,
};
#[cfg(test)]
use lifecycle::GgmlNativeGraphObservationPhase;
use lifecycle::{GgmlGraphLifecycleState, GgmlObservedGraphPlacement, GgmlRunnerExecutionIdentity};
#[cfg(test)]
use memory::{
    ContextBufferChunk, ggml_gallocr_commit_evidence, memory_admission_failure,
    pack_context_buffer_chunks,
};
use memory::{GgmlBackendBufferGuard, GgmlContextGuard, GgmlGraphAllocatorGuard};
pub use ops::GgmlCpuBinaryOp;
#[cfg(test)]
use ops::mul_mat_requires_f32_precision_to_preserve_range;
pub(crate) use ops::{
    GgmlFlashAttentionPrecision, GgmlLstmGateOrder, GgmlMatmulPrecision, GgmlRopeExtParams,
};
pub(crate) use outputs::GgmlComputeOutput;
#[expect(
    unused_imports,
    reason = "Preserve the crate-visible output types at the graph boundary"
)]
pub(crate) use outputs::{GgmlComputeRowsOutput, GgmlCpuGraphOutputSpec, GgmlCpuGraphOutputValue};
use runner::{GgmlCpuStepBufferPool, GgmlSchedulerGraphLifetime};
pub(crate) use runner::{
    GgmlGraphShapeKey, GgmlSameShapePersistentGraph, encoder_same_shape_reuse_is_enabled,
};
use scheduler::{
    GgmlBackendPrivateLeaseOwner, GgmlBackendSchedulerGuard, GgmlSchedulerMemoryOwner,
};
pub(crate) use weights::{
    GgmlLoadedTensor, GgmlLoadedWeightBindingIdentity, GgmlLoadedWeightContext, GgmlStaticTensor,
    GgmlStaticTensorArena, GgmlStaticTensorArenaUsage, LoadedWeightOwnerCache,
    ResidentDeviceCopyCapability, ResidentHostImportCapability,
};
#[cfg(test)]
use weights::{
    GgmlWeightMaterialization, GgmlWeightMaterializationKind, is_loaded_matmul_weight_candidate,
};

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GgmlCpuGraphError {
    #[error("ggml cpu graph context bytes must be positive")]
    InvalidContextBytes,
    #[error("ggml cpu graph node capacity must be positive")]
    InvalidGraphSize,
    #[error("ggml cpu graph thread count must be positive")]
    InvalidThreadCount,
    #[error("ggml cpu graph thread count exceeds ggml threadpool limit: n_threads={n_threads}")]
    ThreadCountOutOfRange { n_threads: usize },
    #[error("ggml cpu graph context initialization failed (bytes={context_bytes})")]
    ContextInitFailed { context_bytes: usize },
    #[error("ggml cpu backend is unavailable")]
    CpuBackendUnavailable,
    #[error("ggml metal backend is unavailable (actual backend: {actual_backend})")]
    MetalBackendUnavailable { actual_backend: String },
    #[error("ggml gpu backend is unavailable (actual backend: {actual_backend})")]
    GpuBackendUnavailable { actual_backend: String },
    #[error(transparent)]
    ExecutionRoute(#[from] ExecutionRouteError),
    #[error("native physical-memory admission failed during {operation}: {reason}")]
    MemoryAdmission {
        operation: &'static str,
        reason: String,
    },
    #[error("ggml cpu graph only supports add in this version, got {operation:?}")]
    UnsupportedOperation { operation: GgmlCpuBinaryOp },
    #[error("ggml cpu graph input tensors are unsupported: {reason}")]
    UnsupportedInputs { reason: &'static str },
    #[error(
        "ggml type {ggml_type} is outside 0..GGML_TYPE_COUNT or is an unassigned or retired slot (tensor: {tensor})"
    )]
    InvalidGgmlType { ggml_type: i64, tensor: String },
    #[error("ggml cpu graph tensor allocation failed for '{tensor}'")]
    TensorAllocationFailed { tensor: &'static str },
    #[error("ggml cpu graph construction failed at '{step}'")]
    GraphBuildFailed { step: &'static str },
    /// Backend-agnostic wording deliberately avoids "cpu graph backend" (an
    /// internal ggml scheduler-plumbing term, not a statement about which
    /// physical device ran out of memory): `backend` names the actual device
    /// (e.g. "Vulkan0", "Metal", "CPU") the allocation targeted, so a
    /// downstream translation layer or user-facing error can say plainly
    /// which backend was out of memory instead of surfacing ggml jargon
    /// (issue #158's report showed a Vulkan OOM misread as a generic "cpu
    /// graph backend" failure).
    #[error("compute buffer allocation failed (backend: {backend})")]
    BackendBufferAllocationFailed { backend: String },
    #[error(
        "ggml cpu graph backend has no device (backend outlived the thread-local \
         backend that owns it); refusing to allocate against a dangling backend"
    )]
    BackendDeviceUnavailable,
    #[error(
        "ggml cpu graph runner identity changed: expected provider={expected_provider} stable_id={expected_stable_id} scheduler={expected_scheduler}, actual provider={actual_provider} stable_id={actual_stable_id} scheduler={actual_scheduler}"
    )]
    RunnerIdentityChanged {
        expected_provider: String,
        expected_stable_id: String,
        expected_scheduler: bool,
        actual_provider: String,
        actual_stable_id: String,
        actual_scheduler: bool,
    },
    #[error("ggml cpu graph runner placement changed: expected={expected:?}, actual={actual:?}")]
    RunnerPlacementChanged {
        expected: Option<ExecutionPlacement>,
        actual: Option<ExecutionPlacement>,
    },
    #[error("ggml cpu graph could not create loaded weight context: {reason}")]
    LoadedWeightContextFailed { reason: String },
    #[error("ggml cpu graph loaded tensor '{tensor}' is missing from context")]
    LoadedTensorMissing { tensor: String },
    #[error(
        "ggml cpu graph input byte width mismatch for '{tensor}': expected={expected}, actual={actual}"
    )]
    InputByteSizeMismatch {
        tensor: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("ggml cpu graph output byte width mismatch: expected={expected}, actual={actual}")]
    OutputByteSizeMismatch { expected: usize, actual: usize },
    #[error("ggml cpu graph compute failed with status={status}")]
    ComputeFailed { status: i32 },
    #[error("ggml cpu graph allocation failed")]
    AllocationFailed,
    #[error("ggml cpu graph execution failed")]
    ExecutionFailed,
    /// The backend device itself is gone (e.g. a Metal/GPU device removed
    /// mid-compute). Terminal and never retried against the same handle.
    #[error("ggml cpu graph device was lost")]
    DeviceLost,
    /// The backend entered an unrecoverable internal state. Same no-retry
    /// contract as [`Self::DeviceLost`].
    #[error("ggml cpu graph backend is poisoned")]
    BackendPoisoned,
    #[error("ggml cpu graph returned unknown status={status}")]
    UnknownComputeStatus { status: i32 },
    /// Graph compute returned `GGML_STATUS_ABORTED` because the installed
    /// abort_callback observed a job cancel. Distinct from [`Self::ComputeFailed`]
    /// so callers map it to `BackendError::TranscriptionCanceled` rather than a
    /// generic session failure. Stable substring `"aborted by cancel request"` is
    /// recognized by the native dispatch rewrite path.
    #[error("ggml graph compute aborted by cancel request")]
    Aborted,
    #[error("ggml graph session was poisoned by an incomplete compute and must be rebuilt")]
    GraphSessionPoisoned,
    #[error("ggml native graph lifecycle evidence failed: {reason}")]
    GraphLifecycleEvidenceFailed { reason: String },
    #[error("ggml cpu graph backend scheduler initialization failed")]
    BackendSchedulerInitFailed,
    #[error("ggml cpu graph backend scheduler is poisoned after an incomplete allocation commit")]
    BackendSchedulerPoisoned,
    #[error(
        "ggml cpu graph cannot replace its backend scheduler while a persistent graph session is alive"
    )]
    PersistentGraphSessionActive,
    #[error(
        "ggml backend returned an invalid graph cancellation capability: mechanism={mechanism}, observation_granularity={observation_granularity}"
    )]
    GraphCancellationContractFailed {
        mechanism: i32,
        observation_granularity: i32,
    },
    #[error("ggml cpu graph backend scheduler graph allocation failed")]
    BackendSchedulerGraphAllocationFailed,
    #[error("ggml cpu graph tensor index out of bounds: index={index}, len={len}")]
    TensorIndexOutOfBounds { index: usize, len: usize },
    #[error("ggml cpu graph tensor bytes are not aligned to f32 width: bytes={bytes}")]
    TensorByteWidthMisaligned { bytes: usize },
    #[error(
        "ggml cpu graph tensor byte range out of bounds for '{tensor}': offset={offset}, len={len}, nbytes={nbytes}"
    )]
    TensorByteRangeOutOfBounds {
        tensor: &'static str,
        offset: usize,
        len: usize,
        nbytes: usize,
    },
    #[error(
        "ggml cpu graph cannot add new tensors or ops after backend allocation has started ({step})"
    )]
    GraphFrozenAfterAllocation { step: &'static str },
    #[error(
        "ggml cpu graph cannot materialize weight tensor '{tensor}' with unsupported rank {rank} (only 1d/2d/3d are supported)"
    )]
    UnsupportedWeightTensorRank { tensor: String, rank: usize },
    #[error("ggml cpu graph tensor upload requires contiguous layout for '{tensor}'")]
    TensorUploadRequiresContiguous { tensor: String },
    #[error(
        "ggml cpu graph tensor upload element-count mismatch for '{tensor}': expected={expected}, actual={actual}"
    )]
    TensorUploadElementCountMismatch {
        tensor: String,
        expected: usize,
        actual: usize,
    },
    #[error(
        "ggml cpu graph tensor upload shape mismatch for '{tensor}': expected={expected:?}, actual={actual:?}"
    )]
    TensorUploadShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error(
        "ggml cpu graph tensor upload byte-width mismatch for '{tensor}': expected={expected}, actual={actual}"
    )]
    TensorUploadByteSizeMismatch {
        tensor: String,
        expected: usize,
        actual: usize,
    },
    #[error("ggml cpu graph invalid permute axes: [{axis0}, {axis1}, {axis2}, {axis3}]")]
    InvalidPermuteAxes {
        axis0: i32,
        axis1: i32,
        axis2: i32,
        axis3: i32,
    },
    #[error(
        "ggml_flash_attn_ext head_dim={head_dim} is not in the Metal backend's supported set {supported:?} (see ggml-metal-device.m FLASH_ATTN_EXT support check); use the naive attention fallback for this head_dim on Metal"
    )]
    FlashAttnExtUnsupportedMetalHeadDim {
        head_dim: usize,
        supported: &'static [usize],
    },
    #[error(
        "ggml_flash_attn_rel_pos is CPU-only; backend={backend:?} must keep the naive mul_mat + rel_shift fallback"
    )]
    FlashAttnRelPosCpuOnly { backend: GgmlCpuGraphBackend },
    /// Cooperative cancel observed between multi-chunk graph computes (Rust
    /// L1.2 prefill/encoder chunk boundaries). Distinct from a hard
    /// `ComputeFailed` so callers can map it to
    /// [`crate::BackendError::TranscriptionCanceled`]. Pause is intentionally
    /// not handled here -- pause stays at the long-form slice boundary.
    #[error("ggml graph compute canceled by transcription control")]
    Canceled,
}

pub struct GgmlCpuGraphRunner {
    cpu_threads: Option<Rc<CpuThreadBudget>>,
    /// `no_alloc` metadata buffer used by `start_graph`. Allocated lazily on
    /// the first `start_graph` so persistent-session and arena-only runners
    /// never commit a second full cgraph metadata arena. Parked again while a
    /// persistent session is live; `start_graph` reallocates if a fallback
    /// rebuild needs it.
    context: Option<GgmlContextGuard>,
    context_bytes: usize,
    backend: GgmlBackendGuard,
    backend_kind: GgmlCpuGraphBackend,
    backend_name: String,
    backend_capabilities: GgmlBackendCapabilities,
    backend_graph_lifecycle: super::backend_graph_lifecycle::BackendGraphLifecycleBinding,
    /// Immutable identity captured from the initialized ggml backend. Request-
    /// local receipt collectors must re-attest its provider-local route on
    /// every compute; full device facts are immutable for this live backend
    /// handle and remain shared here instead of being rebuilt per token.
    execution_identity: GgmlRunnerExecutionIdentity,
    graph_size: usize,
    _scheduler_accel_backends: Vec<GgmlBackendGuard>,
    _scheduler_cpu_fallback: Option<GgmlBackendGuard>,
    scheduler: Option<GgmlBackendSchedulerGuard>,
    /// Grow-to-fit backend buffer reused across `start_graph()` calls for the
    /// CPU, no-scheduler per-token decode path (see `GgmlCpuStepBufferPool`).
    /// Session-scoped: callers that cache this runner across decode sessions
    /// MUST call `release_cpu_step_buffer_pool` when a session/slice ends.
    cpu_step_buffer_pool: GgmlCpuStepBufferPool,
    last_transient_graph_generation: Option<super::GgmlGraphLifecycleGeneration>,
    last_persistent_graph_generation: Option<super::GgmlGraphLifecycleGeneration>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GgmlCpuTensor<'a> {
    raw: NonNull<c_void>,
    /// Provenance is carried with every graph-local tensor so output readback
    /// cannot use a tensor borrowed from another builder or a static arena.
    /// `None` denotes an externally owned input/weight tensor, never a valid
    /// graph-local output declaration.
    #[allow(dead_code)]
    owner_context: Option<NonNull<c_void>>,
    _marker: PhantomData<&'a ()>,
}

pub(crate) struct GgmlCpuGraphBuilder<'a> {
    scheduler_planned_threads: usize,
    cpu_threads: Option<Rc<CpuThreadBudget>>,
    context: NonNull<c_void>,
    backend: NonNull<c_void>,
    backend_kind: GgmlCpuGraphBackend,
    backend_capabilities: GgmlBackendCapabilities,
    runner_identity: GgmlRunnerExecutionIdentity,
    backend_graph_lifecycle: super::backend_graph_lifecycle::BackendGraphLifecycleBinding,
    scheduler: Option<NonNull<c_void>>,
    scheduler_memory_owner: Option<GgmlSchedulerMemoryOwner>,
    scheduler_graph_lifetime: Option<GgmlSchedulerGraphLifetime>,
    backend_private_memory_owner: GgmlBackendPrivateLeaseOwner,
    graph_size: usize,
    buffer: Option<GgmlBackendBufferGuard>,
    graph_allocator: Option<GgmlGraphAllocatorGuard>,
    /// `Some` only for plain `start_graph()` builders on the CPU backend with
    /// no scheduler -- the per-token rebuild path this pool targets. `None`
    /// for persistent-graph-session builders (which already allocate once and
    /// keep that single buffer for the session) and for scheduler-driven
    /// backends (Metal/GPU), which already get grow-to-fit allocation from
    /// the scheduler's own internal `ggml_gallocr`.
    step_buffer_pool: Option<&'a mut GgmlCpuStepBufferPool>,
    /// CUDA/HIP capture is opt-in for persistent sessions only. `start_graph`
    /// one-shot builders leave this false so mixed HIP instantiate is not
    /// paid for encoder/prefill graphs that are dropped after one compute.
    native_capture_allowed: bool,
    /// True once this builder has bound its tensors to backend memory (either
    /// via `buffer` or via `step_buffer_pool`) -- no further tensor creation
    /// is allowed past this point. Tracked separately from `buffer` because
    /// the pool path binds tensors without populating `buffer`.
    frozen: bool,
    prepared_graph: Option<NonNull<c_void>>,
    side_effect_roots: Vec<NonNull<c_void>>,
    /// Tensor identities explicitly marked with `set_output`. Readback only
    /// accepts declarations from this set; ggml's raw tensor flag alone is not
    /// enough because it cannot prove this builder owns the tensor.
    declared_output_tensors: HashSet<usize>,
    /// A failed graph may already have committed `cpy`/`set_rows` nodes into
    /// resident model state. Never execute or upload through that graph again:
    /// its owner must drop it and rebuild a fresh session. Backend handles are
    /// deliberately unaffected because they do not own those model tensors.
    poisoned_after_failed_compute: bool,
    /// A direct Vulkan/CUDA graph holds a provisional domain-exclusive gate
    /// from immediately before first compute until post-compute stats can price
    /// the backend pool high water. The committed lease lives on the cached
    /// backend owner; later fresh-graph builders reuse that row instead of
    /// admitting another native-memory owner per compute.
    direct_graph_private_prepared: bool,
    direct_graph_private_pending: Vec<NativeBackendPrivateMemoryLease>,
    /// Stable process-local identity used by request collectors to count this
    /// graph's node placement once without losing evidence when a warm
    /// persistent graph is reused by a later request.
    execution_graph_id: u64,
    /// Placement is invariant for this built graph. Scan it once, cache the
    /// result, and replay that evidence to each new request collector while
    /// still counting every compute.
    observed_placement: Option<GgmlObservedGraphPlacement>,
    /// The live backend handle cannot change for this builder. Re-querying
    /// `ggml_backend_dev_name` on every token only inflates HIP/Vulkan RTF
    /// (X-ASR longform is 600+ computes). Later steps still re-check request
    /// placement and re-publish the cached identity to a new receipt.
    identity_attested: bool,
    /// Receipt allocation and attempt scope last published. A persistent
    /// builder must re-publish for each new request or sequential attempt,
    /// including when the allocator reuses a dropped collector's address.
    observation_receipt_key:
        Option<crate::models::request_execution_receipt::BackendObservationKey>,
    /// Backend memory stats after graph compute are a request-level high-water
    /// probe, not a per-token metric. X-ASR reuse is 600+ computes; querying
    /// Vulkan/HIP heaps on every joiner step only inflates RTF.
    after_compute_memory_probed: bool,
    lifecycle: Option<GgmlGraphLifecycleState>,
    _runner_borrow: PhantomData<&'a mut GgmlCpuGraphRunner>,
}

/// A graph builder whose ggml context outlives a single token, enabling a
/// built+allocated cgraph to be re-executed across decode steps with only its
/// input tensors refreshed. Field order matters for drop: `builder` (and its
/// backend buffer) is dropped before `_context` frees the ggml context the
/// builder's tensors live in. See `start_persistent_graph_session`.
///
/// Covered by the `persistent_graph_session_reuses_built_graph_*` tests and used
/// by the qwen whole-decoder for build-once/re-run decode (P9 graph reuse).
pub(crate) struct GgmlPersistentGraphSession {
    builder: GgmlCpuGraphBuilder<'static>,
    _context: GgmlContextGuard,
    // A persistent builder stores raw native handles so model runtimes can
    // keep it beside the runner without a self-referential Rust borrow. These
    // shared guards are the lifetime authority: backend/scheduler destruction
    // is deferred until the last session drops, even if its runner drops first.
    _scheduler: Option<GgmlBackendSchedulerGuard>,
    _backend: GgmlBackendGuard,
    _scheduler_accel_backends: Vec<GgmlBackendGuard>,
    _scheduler_cpu_fallback: Option<GgmlBackendGuard>,
}
