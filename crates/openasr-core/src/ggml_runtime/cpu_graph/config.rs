use super::backend::{GgmlBackendGuard, validate_cpu_thread_count};
use super::capabilities::{
    is_generic_gpu_backend_alias, native_argmax_first_op_supported_for_name,
    runtime_gpu_is_available,
};
use super::{
    Cell, DEFAULT_CONTEXT_BYTES, DEFAULT_GRAPH_SIZE, ExecutionProvider, ExecutionRouteError,
    ExecutionRouteRequest, GgmlBackendCapabilities, GgmlCpuGraphError, RefCell,
    ResolvedExecutionRoute, enumerate_compute_devices_from_ggml, ffi, ggml_available_devices,
    resolve_execution_route,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgmlCpuGraphConfig {
    pub context_bytes: usize,
    pub graph_size: usize,
    pub n_threads: Option<usize>,
    pub backend: GgmlCpuGraphBackend,
    pub use_scheduler: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum GgmlCpuGraphBackend {
    Cpu,
    Metal,
    Gpu,
}

/// allowed to pick automatically for this family. `backend == Metal` is
/// exactly "Apple Silicon Metal" (see `default_gpu_backend_for_target`), so
/// `ExceptMetal` precisely targets the M-series measurements without ever
/// touching the discrete-GPU lane (CUDA/HIP/Vulkan), which no family here has
/// been measured to regress on.
///
/// Like the `bool` this replaces, a policy can only ever pin Auto to CPU; it
/// never overrides an explicit per-request `execution_target` preference
/// (see [`GgmlCpuGraphConfig::resolve_family_runtime_backend`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AutoGpuPolicy {
    /// Auto may use any available GPU-class backend (Metal, or the generic
    /// CUDA/HIP/Vulkan lane). Equivalent to the old `auto_gpu_enabled = true`.
    #[default]
    AllBackends,
    /// Auto may use the generic GPU lane (CUDA/HIP/Vulkan) but falls back to
    /// CPU on Apple Silicon Metal specifically.
    ExceptMetal,
    /// Auto never picks a GPU-class backend for this family. Equivalent to
    /// the old `auto_gpu_enabled = false`.
    Never,
}

impl GgmlCpuGraphBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Gpu => "gpu",
        }
    }

    /// GPU-class backends (Metal and the generic discrete-GPU lane:
    /// HIP/CUDA/Vulkan), as opposed to the CPU backend.
    ///
    /// This is a placement classification, not a graph reuse capability.
    /// Only the resolved decode plan authorizes persistent KV writes.
    pub fn is_gpu_class(self) -> bool {
        matches!(self, Self::Metal | Self::Gpu)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlCpuGraphThreadingWorkload {
    Default,
    EncoderPrelude,
    Decoder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GgmlCpuGraphCpuAcceleratorPolicy {
    Auto,
    Disabled,
    Blas,
}

/// Tuning-only default: fixed CPU backend, conservative context/graph-size
/// constants, no scheduler. Deliberately NOT `runtime_default()` -- a
/// `Default` impl is the kind of door a family can reach for without meaning
/// to resolve anything, so it must never silently answer "what backend should
/// this request use". Backend resolution belongs to
/// `ResolvedFamilyRuntimeInput`, computed once from the family's declared
/// policy and the request; a `Default` impl must not become a second,
/// thread-local path to that answer. Callers that need a real resolved
/// backend must say so explicitly, e.g. via
/// `GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend)`.
impl Default for GgmlCpuGraphConfig {
    fn default() -> Self {
        Self::conservative_default()
    }
}

/// Per-request execution-backend preference, installed thread-locally for the
/// duration of a decode (same idiom as the inference-threads override).
/// `GgmlCpuGraphConfig::resolve_runtime_backend` consults it BEFORE the env,
/// so every downstream backend decision - graph configs, runtime cache keys,
/// serve-batch job snapshots, telemetry labels - follows the request instead
/// of the process-global default. Values that cross threads (e.g. qwen
/// serve-batch jobs) materialize the backend on the submitting thread, so the
/// override propagates with the job.
///
/// `Exact` carries a fully resolved route and is fail-closed: init must use
/// that device only (no card swap, no CPU fallback).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestBackendPreference {
    CpuOnly,
    Accelerated,
    Exact(ResolvedExecutionRoute),
}

thread_local! {
    static REQUEST_BACKEND_PREFERENCE: RefCell<Option<RequestBackendPreference>> =
        const { RefCell::new(None) };
}

pub struct RequestBackendOverrideGuard {
    previous: Option<RequestBackendPreference>,
}

impl Drop for RequestBackendOverrideGuard {
    fn drop(&mut self) {
        REQUEST_BACKEND_PREFERENCE.with(|preference| {
            *preference.borrow_mut() = self.previous.take();
        });
    }
}

#[must_use = "the override is uninstalled when the guard drops"]
pub fn install_request_backend_override(
    preference: Option<RequestBackendPreference>,
) -> RequestBackendOverrideGuard {
    let previous = REQUEST_BACKEND_PREFERENCE.with(|cell| {
        let previous = cell.borrow().clone();
        *cell.borrow_mut() = preference;
        previous
    });
    RequestBackendOverrideGuard { previous }
}

pub fn request_backend_override() -> Option<RequestBackendPreference> {
    REQUEST_BACKEND_PREFERENCE.with(|cell| cell.borrow().clone())
}

/// Resolve the request-level route for the current preference against live ggml
/// devices. Used by admission/worker key construction and by GPU backend init.
pub fn resolve_request_execution_route(
    preference: Option<&RequestBackendPreference>,
) -> Result<Option<ResolvedExecutionRoute>, ExecutionRouteError> {
    let request = match preference {
        None => return Ok(None),
        Some(RequestBackendPreference::CpuOnly) => ExecutionRouteRequest::Cpu,
        Some(RequestBackendPreference::Accelerated) => ExecutionRouteRequest::Accelerated,
        Some(RequestBackendPreference::Exact(route)) => {
            return Ok(Some(route.clone()));
        }
    };
    let inventory = enumerate_compute_devices_from_ggml(&ggml_available_devices());
    resolve_execution_route(&request, &inventory).map(Some)
}

impl GgmlCpuGraphConfig {
    pub const THREADS_ENV: &'static str = "OPENASR_GGML_CPU_THREADS";
    pub const BACKEND_ENV: &'static str = "OPENASR_GGML_BACKEND";
    pub const USE_SCHEDULER_ENV: &'static str = "OPENASR_GGML_USE_SCHEDULER";
    pub const CPU_ACCELERATOR_ENV: &'static str = "OPENASR_GGML_CPU_ACCELERATOR";

    pub const fn conservative_default() -> Self {
        Self {
            context_bytes: DEFAULT_CONTEXT_BYTES,
            graph_size: DEFAULT_GRAPH_SIZE,
            n_threads: None,
            backend: GgmlCpuGraphBackend::Cpu,
            use_scheduler: false,
        }
    }

    /// Exact byte capacity a `no_alloc` metadata context needs to hold a forward
    /// graph of up to `graph_size` nodes. The llama.cpp compute-meta formula
    /// (`ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(...)`) is
    /// exact when `graph_size` is the live node count. Families also pass a
    /// *capacity* (4096) as headroom; multiplying a tensor object slot by every
    /// unused cgraph entry then mallocs ~2.1 MiB per session even though the
    /// live graph is a few hundred to ~2k tensors. `ggml_init` always commits
    /// the full `mem_size` (`no_alloc` only skips tensor *data*), so that
    /// headroom showed up as PeakWorkingSet. v0.1.36 kept those contexts at the
    /// 1 MiB bump (`DEFAULT_CONTEXT_BYTES`) while still creating a `graph_size`
    /// cgraph; tiny heads already fit the full formula in well under 1 MiB, and
    /// Zipformer-scale graphs (16384+) keep the full reservation because their
    /// cgraph arrays alone exceed half a MiB. Both `ggml_tensor_overhead` and
    /// `ggml_graph_overhead_custom` are pure size arithmetic and need no
    /// initialized context or loaded backend, so this is safe to call at config
    /// time.
    pub fn metadata_context_bytes(graph_size: usize) -> usize {
        let full = Self::metadata_context_bytes_exact(graph_size);
        if full <= DEFAULT_CONTEXT_BYTES {
            return full;
        }
        let graph = unsafe { ffi::ggml_graph_overhead_custom(graph_size, false) };
        if graph_size <= DEFAULT_GRAPH_SIZE && graph <= DEFAULT_CONTEXT_BYTES / 2 {
            return DEFAULT_CONTEXT_BYTES;
        }
        full
    }

    /// Llama.cpp compute-meta formula with no 1 MiB headroom cap. Families whose
    /// *live* graph objects exceed that bump (deep WeSpeaker ResNets) must use
    /// this instead of passing a 4096-slot capacity into
    /// [`Self::metadata_context_bytes`].
    pub fn metadata_context_bytes_exact(graph_size: usize) -> usize {
        let graph_size = graph_size.max(1);
        let per_tensor = unsafe { ffi::ggml_tensor_overhead() };
        let graph = unsafe { ffi::ggml_graph_overhead_custom(graph_size, false) };
        graph_size.saturating_mul(per_tensor).saturating_add(graph)
    }

    /// Keep the cgraph node capacity and its `no_alloc` metadata backing in
    /// one contract. Family runtimes should use this instead of independently
    /// assigning `graph_size` and a hand-tuned byte constant, which can reserve
    /// hundreds of MiB for a graph that has only a few thousand nodes.
    pub(crate) fn set_graph_node_capacity(&mut self, graph_size: usize) {
        self.graph_size = graph_size.max(1);
        self.context_bytes = Self::metadata_context_bytes(self.graph_size);
    }

    pub fn runtime_default() -> Self {
        Self::runtime_default_for_backend(Self::resolve_runtime_backend())
    }

    /// Same defaults as [`Self::runtime_default`] but for a family whose Auto
    /// backend selection is gated by an [`AutoGpuPolicy`] (see
    /// [`Self::resolve_family_runtime_backend`]) rather than following
    /// `resolve_runtime_backend()` unconditionally. Families that build their
    /// base config from `GgmlCpuGraphConfig::default()`/`runtime_default()`
    /// bypass the family gate entirely (those always resolve the generic
    /// backend); a gated family must start from this instead.
    pub fn gated_runtime_default(policy: AutoGpuPolicy) -> Self {
        Self::runtime_default_for_backend(Self::resolve_family_runtime_backend(policy))
    }

    /// Same defaults as [`Self::runtime_default`]/[`Self::gated_runtime_default`]
    /// but for an already-resolved backend, i.e. the value carried on a
    /// request's [`ResolvedFamilyRuntimeInput`] field. This is the entry
    /// point family graph-config code must use -- it never re-derives the
    /// backend from the override/env itself, so every graph-config call site
    /// within one decode observes the identical value the request was built
    /// with, instead of each site independently re-deriving it.
    pub fn runtime_default_for_resolved_backend(backend: GgmlCpuGraphBackend) -> Self {
        Self::runtime_default_for_backend(backend)
    }

    fn runtime_default_for_backend(backend: GgmlCpuGraphBackend) -> Self {
        Self {
            context_bytes: DEFAULT_CONTEXT_BYTES,
            graph_size: DEFAULT_GRAPH_SIZE,
            n_threads: Self::resolve_runtime_thread_count_for(
                backend,
                GgmlCpuGraphThreadingWorkload::Default,
            ),
            backend,
            use_scheduler: Self::resolve_runtime_scheduler_usage(),
        }
    }

    pub fn resolve_runtime_thread_count_for(
        backend: GgmlCpuGraphBackend,
        workload: GgmlCpuGraphThreadingWorkload,
    ) -> Option<usize> {
        Self::parse_thread_count_env(std::env::var(Self::THREADS_ENV).ok().as_deref())
            .or_else(|| Self::available_parallelism_thread_count(backend, workload))
    }

    fn available_parallelism_thread_count(
        backend: GgmlCpuGraphBackend,
        workload: GgmlCpuGraphThreadingWorkload,
    ) -> Option<usize> {
        std::thread::available_parallelism()
            .ok()
            .map(|value| value.get())
            .map(|value| Self::adaptive_thread_count_for_available(value, backend, workload))
            .and_then(Self::validate_thread_count)
    }

    pub(super) fn adaptive_thread_count_for_available(
        available: usize,
        backend: GgmlCpuGraphBackend,
        workload: GgmlCpuGraphThreadingWorkload,
    ) -> usize {
        if available <= 1 {
            return 1;
        }

        // These fractions are workload-specific perf heuristics, not style
        // constants. Encoder prelude work benefits from wider CPU parallelism,
        // while autoregressive decoder steps are latency-bound and lose more to
        // oversubscription. GPU-class runs also leave CPU headroom for driver
        // work. Do not flatten this table without a multi-core thread sweep
        // (small and large hosts); the bench-suite's single-host RTF gate is not
        // enough evidence for thread policy changes.
        let (numerator, denominator, min_threads) = if backend.is_gpu_class() {
            match workload {
                GgmlCpuGraphThreadingWorkload::EncoderPrelude => (2, 3, 2),
                GgmlCpuGraphThreadingWorkload::Default | GgmlCpuGraphThreadingWorkload::Decoder => {
                    (1, 3, 2)
                }
            }
        } else {
            match workload {
                GgmlCpuGraphThreadingWorkload::Default => (3, 4, 1),
                GgmlCpuGraphThreadingWorkload::EncoderPrelude => (7, 8, 2),
                GgmlCpuGraphThreadingWorkload::Decoder => (1, 2, 2),
            }
        };
        let scaled = available.saturating_mul(numerator) / denominator;
        scaled.clamp(min_threads, available)
    }

    pub(crate) fn parse_thread_count_env(raw: Option<&str>) -> Option<usize> {
        let raw = raw?.trim();
        if raw.is_empty() {
            return None;
        }
        raw.parse::<usize>()
            .ok()
            .and_then(Self::validate_thread_count)
    }

    fn validate_thread_count(n_threads: usize) -> Option<usize> {
        validate_cpu_thread_count(n_threads).ok().map(|_| n_threads)
    }

    /// Narrowed to this module: every caller outside `ggml_runtime` must go
    /// through [`ResolvedFamilyRuntimeInput::resolve`] (a request's own
    /// `backend_preference` field, not this thread-local read) instead of
    /// calling this directly -- that is what makes "a family resolves its
    /// own backend" a compile error rather than a convention. This
    /// TLS-reading form still backs other pre-existing, unrelated
    /// thread-local consumers (the longform multichunk-metal probe, a
    /// family's own post-hoc RAM-fit override check, and this module's own
    /// tests).
    pub(in crate::ggml_runtime) fn resolve_runtime_backend() -> GgmlCpuGraphBackend {
        Self::resolve_backend_for_preference(request_backend_override())
    }

    /// Pure, thread-local-free counterpart of [`Self::resolve_runtime_backend`]:
    /// resolves from an explicit preference value handed in by the caller
    /// instead of reading the thread-local override. This is what
    /// [`ResolvedFamilyRuntimeInput::resolve`] uses to compute a request's
    /// resolved backend directly from its own `backend_preference` field --
    /// installing a value into a thread-local and immediately reading it
    /// back out is not "explicit", it is the propagate-by-global pattern
    /// this whole type exists to remove.
    pub(in crate::ggml_runtime) fn resolve_backend_for_preference(
        preference: Option<RequestBackendPreference>,
    ) -> GgmlCpuGraphBackend {
        match preference {
            Some(RequestBackendPreference::CpuOnly) => GgmlCpuGraphBackend::Cpu,
            Some(RequestBackendPreference::Accelerated) => Self::default_gpu_backend(),
            Some(RequestBackendPreference::Exact(route)) => match route.provider {
                ExecutionProvider::Cpu => GgmlCpuGraphBackend::Cpu,
                ExecutionProvider::Metal => GgmlCpuGraphBackend::Metal,
                ExecutionProvider::Cuda
                | ExecutionProvider::Hip
                | ExecutionProvider::Vulkan
                | ExecutionProvider::Accelerator
                | ExecutionProvider::Unknown => GgmlCpuGraphBackend::Gpu,
            },
            None => Self::parse_backend_env(std::env::var(Self::BACKEND_ENV).ok().as_deref()),
        }
    }

    /// Single choke point for "should this family run on GPU": every family
    /// whose Auto default can be gated (rather than always following
    /// `resolve_runtime_backend()` unconditionally) must resolve its backend
    /// through this function instead of hand-rolling the override check
    /// (dolphin's `dolphin_runtime_backend`, xasr-zipformer's
    /// `encoder_gpu_enabled`, qwen's and moonshine's `*_runtime_graph_config`
    /// are the builtin cases that route through this gate -- see their doc
    /// comments for the per-family policy and its evidence). The
    /// [`AutoGpuPolicy`] is a pure Auto-mode default: it can only ever pin
    /// Auto to CPU, never override an explicit per-request preference. A
    /// request that explicitly asked for `CpuOnly` or
    /// `Accelerated` always gets what it asked for via
    /// `resolve_runtime_backend()`, matching the product rule that hardware
    /// selection is the engine's call only in Auto -- an explicit user choice
    /// always wins, even where auto-mode would have picked differently.
    ///
    /// This is also the function any provenance/telemetry label reporting
    /// "which backend actually ran" for such a family must call (with the
    /// same [`AutoGpuPolicy`] the family itself used) instead of
    /// `resolve_runtime_backend()` directly -- calling the generic resolver
    /// for a gated family's provenance label reports what Auto would
    /// generically pick, not what the family actually decided, which is
    /// exactly the kind of drift that produced a `core.native.backend:metal`
    /// label on a request that in fact ran entirely on CPU.
    ///
    /// `policy` is a pure Auto-mode default: an explicit per-request
    /// preference (`RequestBackendPreference::CpuOnly` /
    /// `::Accelerated`) always wins over it, matching the product rule that
    /// hardware selection is the engine's call only in Auto.
    ///
    /// Narrowed to this module for the same reason as
    /// [`Self::resolve_runtime_backend`]: outside callers use
    /// [`ResolvedFamilyRuntimeInput::resolve`], which resolves through the
    /// pure [`Self::resolve_family_backend_for_preference`] from a request's
    /// own `backend_preference` field exactly once and hands the result down
    /// as an explicit value, instead of every call site independently
    /// installing into and reading back out of the thread-local override.
    pub(in crate::ggml_runtime) fn resolve_family_runtime_backend(
        policy: AutoGpuPolicy,
    ) -> GgmlCpuGraphBackend {
        Self::resolve_family_backend_for_preference(request_backend_override(), policy)
    }

    /// Pure, thread-local-free counterpart of
    /// [`Self::resolve_family_runtime_backend`]: takes the explicit
    /// preference instead of reading it from the thread-local override. This
    /// is the function [`ResolvedFamilyRuntimeInput::resolve`] calls.
    pub(in crate::ggml_runtime) fn resolve_family_backend_for_preference(
        preference: Option<RequestBackendPreference>,
        policy: AutoGpuPolicy,
    ) -> GgmlCpuGraphBackend {
        if preference.is_some() {
            return Self::resolve_backend_for_preference(preference);
        }
        let resolved = Self::resolve_backend_for_preference(None);
        let gate_to_cpu = match policy {
            AutoGpuPolicy::AllBackends => false,
            AutoGpuPolicy::Never => resolved.is_gpu_class(),
            AutoGpuPolicy::ExceptMetal => matches!(resolved, GgmlCpuGraphBackend::Metal),
        };
        if gate_to_cpu {
            GgmlCpuGraphBackend::Cpu
        } else {
            resolved
        }
    }

    pub(crate) fn resolve_backend_name_for(
        backend: GgmlCpuGraphBackend,
    ) -> Result<String, GgmlCpuGraphError> {
        let guard = match backend {
            GgmlCpuGraphBackend::Cpu => GgmlBackendGuard::cpu()?,
            GgmlCpuGraphBackend::Metal => GgmlBackendGuard::metal()?,
            GgmlCpuGraphBackend::Gpu => GgmlBackendGuard::gpu()?,
        };
        Ok(guard.name())
    }

    /// Resolve implementation-specific provider spelling once at the shared
    /// runtime boundary and expose only typed facts to family policy code.
    pub(crate) fn resolve_backend_capabilities_for(
        backend: GgmlCpuGraphBackend,
    ) -> Result<GgmlBackendCapabilities, GgmlCpuGraphError> {
        let name = Self::resolve_backend_name_for(backend)?;
        Ok(GgmlBackendCapabilities::resolve(backend, &name)
            .with_native_argmax_first_op(native_argmax_first_op_supported_for_name(backend, &name)))
    }
}

impl GgmlCpuGraphConfig {
    fn parse_backend_env(raw: Option<&str>) -> GgmlCpuGraphBackend {
        match raw.map(str::trim).filter(|value| !value.is_empty()) {
            Some(value) if value.eq_ignore_ascii_case("metal") => GgmlCpuGraphBackend::Metal,
            Some(value) if value.eq_ignore_ascii_case("gpu") => Self::default_gpu_backend(),
            Some(value) if is_generic_gpu_backend_alias(value) => GgmlCpuGraphBackend::Gpu,
            Some(value) if value.eq_ignore_ascii_case("cpu") => GgmlCpuGraphBackend::Cpu,
            _ => Self::default_runtime_backend(),
        }
    }

    #[cfg(test)]
    pub(super) fn parse_backend_env_with_default(
        raw: Option<&str>,
        default_backend: GgmlCpuGraphBackend,
    ) -> GgmlCpuGraphBackend {
        match raw.map(str::trim).filter(|value| !value.is_empty()) {
            Some(value) if value.eq_ignore_ascii_case("metal") => GgmlCpuGraphBackend::Metal,
            Some(value) if value.eq_ignore_ascii_case("gpu") => {
                Self::default_gpu_backend_for_target()
            }
            Some(value) if is_generic_gpu_backend_alias(value) => GgmlCpuGraphBackend::Gpu,
            Some(value) if value.eq_ignore_ascii_case("cpu") => GgmlCpuGraphBackend::Cpu,
            _ => default_backend,
        }
    }

    pub(super) fn default_runtime_backend() -> GgmlCpuGraphBackend {
        if runtime_gpu_is_available() {
            Self::default_gpu_backend()
        } else {
            GgmlCpuGraphBackend::Cpu
        }
    }

    fn default_gpu_backend() -> GgmlCpuGraphBackend {
        Self::default_gpu_backend_for_target()
    }

    #[cfg(target_os = "macos")]
    pub(super) fn default_gpu_backend_for_target() -> GgmlCpuGraphBackend {
        GgmlCpuGraphBackend::Metal
    }

    #[cfg(not(target_os = "macos"))]
    pub(super) fn default_gpu_backend_for_target() -> GgmlCpuGraphBackend {
        GgmlCpuGraphBackend::Gpu
    }

    pub fn resolve_runtime_scheduler_usage() -> bool {
        match std::env::var(Self::USE_SCHEDULER_ENV).ok() {
            Some(raw) => Self::parse_bool_env(Some(raw.as_str())),
            None => true,
        }
    }

    fn parse_bool_env(raw: Option<&str>) -> bool {
        matches!(
            raw.map(str::trim).filter(|value| !value.is_empty()),
            Some(value)
                if value.eq_ignore_ascii_case("1")
                    || value.eq_ignore_ascii_case("true")
                    || value.eq_ignore_ascii_case("yes")
                    || value.eq_ignore_ascii_case("on")
        )
    }

    pub(super) fn resolve_runtime_cpu_accelerator_policy(
        backend: GgmlCpuGraphBackend,
    ) -> GgmlCpuGraphCpuAcceleratorPolicy {
        Self::resolve_runtime_cpu_accelerator_policy_with_env(
            std::env::var(Self::CPU_ACCELERATOR_ENV).ok().as_deref(),
            backend,
        )
    }

    pub(super) fn resolve_runtime_cpu_accelerator_policy_with_env(
        raw: Option<&str>,
        backend: GgmlCpuGraphBackend,
    ) -> GgmlCpuGraphCpuAcceleratorPolicy {
        match raw.map(str::trim).filter(|value| !value.is_empty()) {
            Some(value) => Self::parse_cpu_accelerator_env(Some(value)),
            None => {
                if matches!(
                    backend,
                    GgmlCpuGraphBackend::Metal | GgmlCpuGraphBackend::Gpu
                ) {
                    GgmlCpuGraphCpuAcceleratorPolicy::Disabled
                } else {
                    GgmlCpuGraphCpuAcceleratorPolicy::Auto
                }
            }
        }
    }

    pub(super) fn parse_cpu_accelerator_env(raw: Option<&str>) -> GgmlCpuGraphCpuAcceleratorPolicy {
        let normalized = raw.map(str::trim).filter(|value| !value.is_empty());
        match normalized {
            Some(value)
                if value.eq_ignore_ascii_case("off")
                    || value.eq_ignore_ascii_case("none")
                    || value.eq_ignore_ascii_case("0") =>
            {
                GgmlCpuGraphCpuAcceleratorPolicy::Disabled
            }
            Some(value) if value.eq_ignore_ascii_case("blas") => {
                GgmlCpuGraphCpuAcceleratorPolicy::Blas
            }
            _ => GgmlCpuGraphCpuAcceleratorPolicy::Auto,
        }
    }

    pub fn cpu_accelerator_enabled_for_backend(backend: GgmlCpuGraphBackend) -> bool {
        !matches!(
            Self::resolve_runtime_cpu_accelerator_policy(backend),
            GgmlCpuGraphCpuAcceleratorPolicy::Disabled
        )
    }

    pub fn cpu_accelerator_enabled_with_env(
        raw: Option<&str>,
        backend: GgmlCpuGraphBackend,
    ) -> bool {
        !matches!(
            Self::resolve_runtime_cpu_accelerator_policy_with_env(raw, backend),
            GgmlCpuGraphCpuAcceleratorPolicy::Disabled
        )
    }
}

// Mirrors GGML_DEFAULT_N_THREADS and GGML_MAX_N_THREADS in ggml.h.
pub(super) const GGML_DEFAULT_N_THREADS: usize = 4;

pub(super) const GGML_MAX_N_THREADS: usize = 512;

/// One CPU backend per runner, including scheduler fallbacks. Persistent
/// sessions can outlive the runner and alternate with transient builders, so
/// they must share the last successful setting, not snapshot it per graph.
pub(super) struct CpuThreadBudget {
    pub(super) cpu: GgmlBackendGuard,
    #[cfg(target_os = "macos")]
    pub(super) accelerators: Vec<GgmlBackendGuard>,
    pub(super) baseline: Cell<usize>,
    pub(super) applied: Cell<usize>,
    #[cfg(test)]
    pub(super) setter_calls: Cell<usize>,
}

impl CpuThreadBudget {
    pub(super) fn apply_for_compute(&self) -> Result<(), GgmlCpuGraphError> {
        let threads = crate::models::graph_runtime_config::request_inference_threads_override()
            .unwrap_or_else(|| self.baseline.get());
        self.apply(threads)
    }

    pub(super) fn apply(&self, threads: usize) -> Result<(), GgmlCpuGraphError> {
        if self.applied.get() != threads {
            self.cpu.set_n_threads(threads)?;
            #[cfg(test)]
            self.setter_calls.set(self.setter_calls.get() + 1);
            #[cfg(target_os = "macos")]
            for accelerator in &self.accelerators {
                accelerator.set_n_threads_if_supported(threads)?;
            }
            self.applied.set(threads);
        }
        Ok(())
    }
}
