use super::backend::GgmlBackendGuard;
use super::{
    Duration, ExecutionPlacement, ExecutionProvider, GgmlBackendKind, GgmlCpuGraphBackend, Instant,
    Mutex, NonNull, RequestBackendPreference, ResolvedExecutionRoute, ensure_backends_loaded,
    enumerate_compute_devices_from_ggml, ffi, ggml_available_devices,
};

/// `head_dim` (q/k/v ne0) values the Metal `GGML_OP_FLASH_ATTN_EXT` support
/// check accepts, mirrored from `ggml-metal-device.m`'s
/// `ggml_metal_device_supports_op` switch on `GGML_OP_FLASH_ATTN_EXT` ("for
/// new head sizes, add checks here"). Any other head_dim silently falls back
/// to a CPU-side (non-Metal) path inside ggml or asserts, depending on ggml
/// version, so `flash_attn_ext` fails closed here instead of trusting the
/// caller to have picked a supported head_dim.
pub(super) const METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS: &[usize] = &[
    32, 40, 48, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512, 576,
];

/// Pure predicate behind `ensure_flash_attn_ext_metal_head_dim_supported`,
/// pulled out of the tensor-bearing method so the whitelist logic is testable
/// without standing up a live Metal backend. Only the Metal backend enforces
/// the whitelist; CPU/Gpu accept any head_dim `flash_attn_ext`'s other shape
/// checks already allow.
pub(super) fn flash_attn_ext_head_dim_supported_on_backend(
    backend_kind: GgmlCpuGraphBackend,
    head_dim: usize,
) -> bool {
    backend_kind != GgmlCpuGraphBackend::Metal
        || METAL_FLASH_ATTN_EXT_SUPPORTED_HEAD_DIMS.contains(&head_dim)
}

pub(super) fn backend_satisfies_execution_placement(
    backend: GgmlCpuGraphBackend,
    placement: Option<ExecutionPlacement>,
) -> bool {
    placement != Some(ExecutionPlacement::FullDevice) || backend.is_gpu_class()
}

pub(super) fn scheduler_allows_cpu_participants(
    backend: GgmlCpuGraphBackend,
    placement: Option<ExecutionPlacement>,
) -> bool {
    !(backend.is_gpu_class() && placement == Some(ExecutionPlacement::FullDevice))
}

/// Backend-neutral kernel facts resolved once when a runner is created.
///
/// Family graph code consumes these facts instead of parsing implementation
/// names such as `HIP0` or `Vulkan0`. Keeping provider-name recognition in the
/// shared runtime prevents each family from growing its own incomplete
/// platform table, while the conservative defaults preserve correctness for
/// an unknown future backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GgmlBackendCapabilities {
    known_discrete_gpu: bool,
    vulkan: bool,
    f16_lhs_f32_rhs_mul_mat_requires_f32_precision: bool,
    multi_query_prefill_width_multiple: usize,
    pub(super) prefer_strided_gqa: bool,
    /// Native `GGML_OP_ARGMAX_FIRST` declaration from
    /// `ggml_backend_dev_supports_op`. This is not compact-output
    /// authorization: production `NativeFirstMaxToken` still requires the
    /// proven evidence dimensions / three-layer receipts.
    native_argmax_first_op: bool,
}

impl GgmlBackendCapabilities {
    pub(super) fn resolve(backend: GgmlCpuGraphBackend, backend_name: &str) -> Self {
        if !matches!(backend, GgmlCpuGraphBackend::Gpu) {
            return Self {
                known_discrete_gpu: false,
                vulkan: false,
                f16_lhs_f32_rhs_mul_mat_requires_f32_precision: false,
                multi_query_prefill_width_multiple: 1,
                prefer_strided_gqa: false,
                native_argmax_first_op: false,
            };
        }
        let name = backend_name.to_ascii_lowercase();
        let is_hip = name.contains("hip") || name.contains("rocm");
        let vulkan = name.contains("vulkan");
        let known_discrete_gpu =
            is_hip || name.contains("cuda") || name.contains("nvidia") || vulkan;
        Self {
            known_discrete_gpu,
            vulkan,
            // CUDA/HIP-style F16 matmul pipelines may down-convert an F32 RHS
            // before accumulation, so values above F16's finite range require
            // ggml's explicit F32 precision contract. Vulkan's default mixed
            // pipeline preserves the range already and is materially faster;
            // keep its validated default rather than forcing the slower path.
            // Unknown generic-GPU providers stay on the correctness-first side.
            f16_lhs_f32_rhs_mul_mat_requires_f32_precision: !vulkan,
            // Measured ggml HIP/ROCm kernels require even multi-token query
            // widths; all other known providers accept unit alignment. An
            // unknown provider remains conservative through
            // `known_discrete_gpu == false` at the family policy layer.
            multi_query_prefill_width_multiple: if is_hip { 2 } else { 1 },
            // Small pointer-batched GEMMs can take seconds on Windows ROCm.
            prefer_strided_gqa: cfg!(target_os = "windows") && is_hip,
            // Provider spelling never declares ARGMAX_FIRST. Live
            // `supports_op` is applied through
            // [`Self::with_native_argmax_first_op`] at the shared runtime
            // boundary.
            native_argmax_first_op: false,
        }
    }

    pub(crate) const fn is_known_discrete_gpu(self) -> bool {
        self.known_discrete_gpu
    }

    pub(crate) const fn is_vulkan(self) -> bool {
        self.vulkan
    }

    pub(crate) const fn f16_lhs_f32_rhs_mul_mat_requires_f32_precision(self) -> bool {
        self.f16_lhs_f32_rhs_mul_mat_requires_f32_precision
    }

    pub(crate) const fn multi_query_prefill_width_multiple(self) -> usize {
        self.multi_query_prefill_width_multiple
    }

    pub(crate) const fn supports_native_argmax_first_op(self) -> bool {
        self.native_argmax_first_op
    }

    /// Attach the live `ggml_backend_dev_supports_op` declaration. This does
    /// not authorize compact output by itself.
    pub(crate) const fn with_native_argmax_first_op(mut self, supported: bool) -> Self {
        self.native_argmax_first_op = supported;
        self
    }

    #[cfg(test)]
    pub(crate) fn from_backend_for_test(backend: GgmlCpuGraphBackend, backend_name: &str) -> Self {
        Self::resolve(backend, backend_name)
    }
}

pub(super) fn selected_backend_device(
    preference: Option<&RequestBackendPreference>,
    backend: GgmlCpuGraphBackend,
) -> Option<crate::ggml_runtime::GgmlBackendDevice> {
    let devices = crate::ggml_runtime::backend::devices_for_operator_support();
    match preference {
        Some(RequestBackendPreference::Exact(route)) => devices.into_iter().find(|device| {
            device.name == route.stable_id
                && ExecutionProvider::from_backend_name(&device.name) == route.provider
                && graph_backend_matches_device(backend, device)
        }),
        Some(RequestBackendPreference::CpuOnly) | None if backend == GgmlCpuGraphBackend::Cpu => {
            devices
                .into_iter()
                .find(|device| graph_backend_matches_device(backend, device))
        }
        Some(RequestBackendPreference::Accelerated) | None if backend.is_gpu_class() => devices
            .into_iter()
            .find(|device| graph_backend_matches_device(backend, device)),
        Some(RequestBackendPreference::Accelerated)
        | Some(RequestBackendPreference::CpuOnly)
        | None => None,
    }
}

fn graph_backend_matches_device(
    backend: GgmlCpuGraphBackend,
    device: &crate::ggml_runtime::GgmlBackendDevice,
) -> bool {
    let provider = ExecutionProvider::from_backend_name(&device.name);
    match backend {
        GgmlCpuGraphBackend::Cpu => {
            matches!(provider, ExecutionProvider::Cpu)
                || device.kind == crate::ggml_runtime::GgmlBackendKind::Cpu
        }
        GgmlCpuGraphBackend::Metal => matches!(provider, ExecutionProvider::Metal),
        GgmlCpuGraphBackend::Gpu => {
            device.kind.is_gpu()
                && !matches!(provider, ExecutionProvider::Metal | ExecutionProvider::Cpu)
        }
    }
}

pub(super) fn native_argmax_first_op_supported_for_name(
    backend: GgmlCpuGraphBackend,
    backend_name: &str,
) -> bool {
    crate::ggml_runtime::backend::devices_for_operator_support()
        .into_iter()
        .any(|device| {
            device.name == backend_name
                && graph_backend_matches_device(backend, &device)
                && device.supports_argmax_first()
        })
}

pub(super) fn native_argmax_first_op_supported_by_guard(backend: &GgmlBackendGuard) -> bool {
    let device = unsafe { ffi::ggml_backend_get_device(backend.raw.as_ptr()) };
    NonNull::new(device).is_some_and(crate::ggml_runtime::backend::device_supports_argmax_first)
}

/// Resolved, request-scoped execution input handed down to family code as an
/// explicit value -- a required field on the work object that reaches family
/// code (`GgmlAsrExecutionViewRequest`, `GgmlAsrStreamingSessionRequest`, and the
/// serve-batch job types), never a thread-local. Computed once, from the
/// family's declared [`AutoGpuPolicy`] and the request's own
/// `backend_preference` field (see [`Self::resolve`]), so every graph-build
/// call site reads the identical value from the object it was already given
/// -- including across an OS-thread boundary (materialize on the submitting
/// thread, carry the value itself into the work item; never re-derive on the
/// worker thread) -- instead of each site independently re-deriving it from
/// a thread-local override that only ever worked on the installing thread.
///
/// Deliberately a struct, not a bare [`GgmlCpuGraphBackend`]: it is expected
/// to grow a resolved content identity / already-open runtime source
/// alongside the backend, which only requires adding a field here -- not
/// another signature change at every call site already carrying this type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GgmlNativeGqaCapability {
    Validated,
    Unsupported,
}

impl GgmlNativeGqaCapability {
    pub(crate) const fn is_validated(self) -> bool {
        matches!(self, Self::Validated)
    }
}

pub(super) fn resolve_native_gqa_capability(
    preference: Option<&RequestBackendPreference>,
    backend: GgmlCpuGraphBackend,
) -> GgmlNativeGqaCapability {
    match backend {
        GgmlCpuGraphBackend::Cpu | GgmlCpuGraphBackend::Metal => GgmlNativeGqaCapability::Validated,
        GgmlCpuGraphBackend::Gpu => match preference {
            Some(RequestBackendPreference::Exact(route))
                if matches!(
                    route.provider,
                    ExecutionProvider::Cuda | ExecutionProvider::Vulkan
                ) =>
            {
                GgmlNativeGqaCapability::Validated
            }
            Some(RequestBackendPreference::CpuOnly)
            | Some(RequestBackendPreference::Accelerated)
            | Some(RequestBackendPreference::Exact(_))
            | None => GgmlNativeGqaCapability::Unsupported,
        },
    }
}

/// Outcome of one completed (non-panicking) GPU probe. Deliberately distinct
/// from "the probe attempt panicked" (see [`GpuProbeCache::get_or_probe`]):
/// `Detected`/`NotDetected` both mean the registry introspection ran to
/// completion and is trustworthy, whereas a panicked attempt learned nothing
/// and must never be conflated with a confirmed `NotDetected`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GpuProbeOutcome {
    Detected,
    NotDetected,
}

impl GpuProbeOutcome {
    fn from_detected(detected: bool) -> Self {
        if detected {
            Self::Detected
        } else {
            Self::NotDetected
        }
    }

    fn is_detected(self) -> bool {
        matches!(self, Self::Detected)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Detected => "detected",
            Self::NotDetected => "not_detected",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GpuProbeState {
    pub(super) outcome: GpuProbeOutcome,
    pub(super) checked_at: Instant,
}

/// How long a *negative* ("no GPU") probe result is trusted before the next
/// caller re-probes instead of reusing it. A confirmed `Detected` result never
/// expires -- once the registry has genuinely reported an accelerated backend
/// it stays reportable for the rest of the process, so there is no transient
/// failure mode to guard against on that side. A `NotDetected` result has no
/// such guarantee: `ggml_backend_init_best`/the device registry give no error
/// code, so a transient hiccup (a GPU backend plugin dlopen failing under
/// host memory/FD pressure, a Metal device momentarily refusing to allocate)
/// surfaces through the exact same "no accelerated backend" shape as a
/// genuinely GPU-less host. Since the two are indistinguishable at this API
/// boundary, `NotDetected` is treated as provisional and bounded to this TTL
/// rather than cached forever -- this is what turns "one bad probe silently
/// degrades the rest of the process to CPU" into "one bad probe silently
/// degrades the process for at most this long", matching the timeout-style
/// TTLs already used elsewhere in this crate (e.g. `pull.rs`'s
/// `HTTP_STALL_TIMEOUT`) rather than inventing a new caching idiom.
pub(super) const GPU_PROBE_NEGATIVE_TTL: Duration = Duration::from_secs(30);

/// Single-slot cache for a GPU-availability probe, generic over the probe
/// closure so it is unit-testable without touching the real ggml FFI or the
/// process-global cache other tests/production code share. See
/// [`GPU_PROBE_NEGATIVE_TTL`] for the caching asymmetry rationale.
pub(super) struct GpuProbeCache {
    pub(super) state: Mutex<Option<GpuProbeState>>,
}

impl GpuProbeCache {
    pub(super) const fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    /// Returns whether a GPU is available, running `probe` only when there is
    /// no cached state or a cached `NotDetected` has aged past
    /// `GPU_PROBE_NEGATIVE_TTL`. `probe` is run behind `catch_unwind`: if it
    /// panics (rather than returning a clean `bool`), that attempt taught us
    /// nothing, so the cache is left untouched (a poisoned lock from a panic
    /// mid-probe is likewise treated as "no verdict yet", not as a negative)
    /// and the very next call retries from scratch -- a failed probe is never
    /// allowed to calcify into a permanent false. Every completed probe
    /// (detected, not detected, or failed) logs one line via
    /// `stage_timing::log_event`, matching the `server_boot`
    /// `stage=ggml_backend` line's style, so an Auto request silently landing
    /// on CPU is now visible in the daemon log instead of invisible.
    pub(super) fn get_or_probe(
        &self,
        probe: impl FnOnce() -> bool + std::panic::UnwindSafe,
    ) -> bool {
        let now = Instant::now();
        if let Some(state) = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            let still_trusted = state.outcome.is_detected()
                || now.duration_since(state.checked_at) < GPU_PROBE_NEGATIVE_TTL;
            if still_trusted {
                return state.outcome.is_detected();
            }
        }

        match std::panic::catch_unwind(probe) {
            Ok(detected) => {
                let outcome = GpuProbeOutcome::from_detected(detected);
                crate::stage_timing::log_event("gpu_probe", gpu_probe_log_message(outcome));
                *self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(GpuProbeState {
                    outcome,
                    checked_at: now,
                });
                detected
            }
            Err(_panic_payload) => {
                // Deliberately do not write to `self.state`: a panicked probe
                // leaves whatever was cached before untouched (falling back to
                // it below if present) so a single bad attempt never poisons
                // the outcome for callers after it, and the very next call
                // re-probes rather than inheriting this failure.
                crate::stage_timing::log_event("gpu_probe", gpu_probe_failed_log_message());
                self.state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .as_ref()
                    .map(|state| state.outcome.is_detected())
                    .unwrap_or(false)
            }
        }
    }
}

pub(super) fn gpu_probe_log_message(outcome: GpuProbeOutcome) -> String {
    format!(
        "stage=detect result={} cache={}",
        outcome.as_str(),
        if outcome.is_detected() {
            "permanent"
        } else {
            "ttl_30s"
        }
    )
}

pub(super) fn gpu_probe_failed_log_message() -> &'static str {
    "stage=detect result=probe_failed cache=none (retrying on next call)"
}

static GPU_PROBE_CACHE: GpuProbeCache = GpuProbeCache::new();

pub(super) fn runtime_gpu_is_available() -> bool {
    GPU_PROBE_CACHE.get_or_probe(detect_gpu_available)
}

/// The actual ggml registry introspection `runtime_gpu_is_available` caches.
/// Pulled into its own function (rather than inlined into the probe closure
/// at the call site) purely so its FFI calls read the same as before this
/// change; the caching/logging/failure semantics all live in
/// [`GpuProbeCache`].
fn detect_gpu_available() -> bool {
    // Register plugin backends before the first registry query — under
    // GGML_BACKEND_DL the registry is otherwise empty and a stale cache would
    // read as "no GPU" forever.
    ensure_backends_loaded();
    // Enumerate registry devices only. `ggml_backend_init_best` constructs a
    // full Vulkan/HIP backend context (command pools, fences) and freeing it
    // still leaves AMD WDDM ~2.1MiB host slabs in PeakWorkingSet.
    ggml_available_devices()
        .into_iter()
        .any(|device| backend_kind_is_accelerated(device.kind))
}

pub(super) fn is_generic_gpu_backend_alias(value: &str) -> bool {
    value.eq_ignore_ascii_case("hip")
        || value.eq_ignore_ascii_case("rocm")
        || value.eq_ignore_ascii_case("cuda")
        || value.eq_ignore_ascii_case("vulkan")
}

fn backend_kind_is_accelerated(kind: GgmlBackendKind) -> bool {
    matches!(
        kind,
        GgmlBackendKind::Gpu | GgmlBackendKind::IntegratedGpu | GgmlBackendKind::Accelerator
    )
}

pub(super) fn find_ggml_device_for_route<'a>(
    devices: &'a [crate::ggml_runtime::GgmlBackendDevice],
    route: &ResolvedExecutionRoute,
) -> Option<&'a crate::ggml_runtime::GgmlBackendDevice> {
    let inventory = enumerate_compute_devices_from_ggml(devices);
    let matched = inventory.iter().find(|device| {
        device.provider == route.provider
            && device.stable_id == route.stable_id
            && match (
                device.addressability.physical_key(),
                route.addressability.physical_key(),
            ) {
                (Some(left), Some(right)) => left == right,
                (None, None) => {
                    device.registry_ordinal == route.registry_ordinal
                        || device.stable_id == route.stable_id
                }
                _ => false,
            }
    })?;
    devices.get(matched.registry_ordinal)
}
