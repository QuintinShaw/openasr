use super::capabilities::find_ggml_device_for_route;
use super::config::{GGML_MAX_N_THREADS, GgmlCpuGraphCpuAcceleratorPolicy};
use super::lifecycle::GgmlRunnerExecutionIdentity;
use super::memory::record_device_unavailable;
use super::{
    CStr, ExecutionProvider, ExecutionRouteCacheKey, ExecutionRouteError, GgmlCpuGraphBackend,
    GgmlCpuGraphError, GgmlRuntimeError, HashMap, HashSet, NativeBackendPrivateMemoryLease,
    NonNull, PhysicalDeviceKey, Rc, RefCell, RequestBackendPreference, ResolvedExecutionRoute,
    c_int, c_void, ensure_backends_loaded, enumerate_compute_devices_from_ggml, ffi,
    ggml_available_devices, ptr, ranked_preferred_accelerated_devices, request_backend_override,
};

#[derive(Clone)]
pub(super) struct GgmlBackendGuard {
    pub(super) raw: NonNull<c_void>,
    /// Broker leases for backend-private retained high-water allocations.
    /// Cached GPU handles share this owner with their cache entry; ordinary
    /// CPU handles own it directly. The native backend is freed before these
    /// leases drop, so the ledger never refunds bytes ahead of reality.
    pub(super) private_memory_leases: Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
    _lifetime: Rc<GgmlBackendLifetime>,
}

pub(super) struct GgmlBackendLifetime {
    raw: NonNull<c_void>,
    private_memory_leases: Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
    _receipt_owner: Option<crate::models::runtime_receipts::RuntimeOwnerGuard>,
}

struct GgmlCachedBackendGuard {
    raw: NonNull<c_void>,
    private_memory_leases: Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
    _lifetime: Rc<GgmlBackendLifetime>,
}

/// GPU-class backends are expensive to initialize (device enumeration + driver
/// context creation) and are safe to keep resident for the thread's lifetime,
/// so they are cached per-thread per resolved route. The cache entry and every
/// handed-out guard share the same native lifetime owner.
///
/// The table is a thread-affine implementation detail, not a process-global
/// owner. The cache key is the device: a Vulkan/HIP/CUDA context is
/// thread+device state, not a request. Unscoped name/capability probes that
/// used to init+drop a throwaway backend left AMD WDDM ~2.1MiB host slabs in
/// PeakWorkingSet after `ggml_backend_free`.
///
/// Invariant: a cache entry's [`CachedBackendKey`] is always the route of the
/// device that was actually initialized. Preferred/Auto may Optimus-fall
/// through discrete -> iGPU, but each successful init is inserted under that
/// device's own key -- never under a preferred route key while holding a
/// different card. Exact never falls through.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum CachedBackendDeviceKey {
    /// System-default Metal device (Auto/Accelerated). Exact uses `Route`.
    Metal,
    /// Exact pin keyed by resolved route identity, including Metal.
    Route(ExecutionRouteCacheKey),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct CachedBackendKey {
    pub(super) device: CachedBackendDeviceKey,
}

impl CachedBackendKey {
    pub(super) fn for_current_scope(device: CachedBackendDeviceKey) -> Self {
        // Do not require current_native_execution_scope_id: Vulkan BUFFER
        // quotes and name/capability probes run before NES is installed, and
        // a throwaway `ggml_backend_dev_init` is not reclaimed by AMD WDDM.
        Self { device }
    }
}

thread_local! {
    static THREAD_BACKEND_CACHE_BY_KIND: RefCell<HashMap<CachedBackendKey, GgmlCachedBackendGuard>> =
        RefCell::new(HashMap::new());
    /// Raw addresses of backend handles that returned `GGML_STATUS_DEVICE_LOST`
    /// or `GGML_STATUS_BACKEND_POISONED` from a graph compute on this thread.
    /// Stored as `usize` (never dereferenced) purely for pointer-identity
    /// comparison -- see `mark_backend_poisoned_sticky`.
    static THREAD_POISONED_BACKEND_ADDRS: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
    /// Backend handles whose first native lifecycle observe reported
    /// capture-unsupported. Capture support is a backend-handle constant, so
    /// later start_graph builders skip the FFI probe instead of paying it on
    /// every fresh graph (Vulkan on this GPU).
    pub(super) static THREAD_CAPTURE_UNSUPPORTED_BACKEND_ADDRS: RefCell<HashSet<usize>> =
        RefCell::new(HashSet::new());
}

/// Sticky, thread-scoped poison for a backend handle that reported
/// `DeviceLost` or `BackendPoisoned`. Distinct from the per-session
/// `poisoned_after_failed_compute` flag: a session/graph is scoped to one
/// caller's build, but a *cached* GPU/Metal backend (`THREAD_BACKEND_CACHE_BY_KIND`)
/// is handed out to every future caller on this thread, so a device-fatal
/// status must additionally evict it from that cache and remember its address
/// as poisoned -- otherwise the next unrelated caller would transparently get
/// the same broken handle back.
///
/// The evicted cache entry is deliberately leaked (`mem::forget`), never
/// freed: calling `ggml_backend_free` on a backend that just reported its
/// device is lost or its internal state is corrupt is not assumed to be safe.
pub(super) fn mark_backend_poisoned_sticky(raw: NonNull<c_void>) {
    let addr = raw.as_ptr() as usize;
    THREAD_POISONED_BACKEND_ADDRS.with(|poisoned| {
        poisoned.borrow_mut().insert(addr);
    });
    THREAD_BACKEND_CACHE_BY_KIND.with(|cache| {
        let mut cache = cache.borrow_mut();
        let stale_keys: Vec<CachedBackendKey> = cache
            .iter()
            .filter(|(_, guard)| guard.raw.as_ptr() as usize == addr)
            .map(|(key, _)| key.clone())
            .collect();
        for key in stale_keys {
            if let Some(guard) = cache.remove(&key) {
                let mut leases = guard.private_memory_leases.borrow_mut();
                for lease in leases.iter_mut() {
                    lease.quarantine();
                }
                drop(leases);
                std::mem::forget(guard);
            }
        }
    });
}

/// True if `raw` was previously reported `DeviceLost`/`BackendPoisoned` on
/// this thread. Used defensively by the cache lookup path so a poisoned
/// address can never be handed out again even if something re-inserts it.
pub(super) fn is_backend_poisoned(raw: NonNull<c_void>) -> bool {
    let addr = raw.as_ptr() as usize;
    THREAD_POISONED_BACKEND_ADDRS.with(|poisoned| poisoned.borrow().contains(&addr))
}

impl GgmlBackendGuard {
    fn from_owned(
        raw: NonNull<c_void>,
        private_memory_leases: Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
    ) -> Self {
        Self {
            raw,
            private_memory_leases: Rc::clone(&private_memory_leases),
            _lifetime: Rc::new(GgmlBackendLifetime {
                raw,
                private_memory_leases,
                _receipt_owner: None,
            }),
        }
    }

    fn from_shared_lifetime(
        raw: NonNull<c_void>,
        private_memory_leases: Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
        lifetime: Rc<GgmlBackendLifetime>,
    ) -> Self {
        debug_assert_eq!(lifetime.raw, raw);
        Self {
            raw,
            private_memory_leases,
            _lifetime: lifetime,
        }
    }

    pub(super) fn cpu() -> Result<Self, GgmlCpuGraphError> {
        // Registry path, not ggml_backend_cpu_init: under GGML_BACKEND_DL the CPU
        // backend is a loaded plugin (ggml-cpu-<variant>.dll) whose init symbol is
        // not linked into the host. init_by_type works for static builds too.
        ensure_backends_loaded();
        let raw = unsafe {
            ffi::ggml_backend_init_by_type(ffi::GGML_BACKEND_DEVICE_TYPE_CPU, std::ptr::null())
        };
        let raw = NonNull::new(raw).ok_or_else(|| {
            record_device_unavailable(
                "cpu-backend/init",
                "CPU backend initialization returned null",
            );
            GgmlCpuGraphError::CpuBackendUnavailable
        })?;
        Ok(Self::from_owned(raw, Rc::new(RefCell::new(Vec::new()))))
    }

    pub(super) fn metal() -> Result<Self, GgmlCpuGraphError> {
        match request_backend_override() {
            Some(RequestBackendPreference::Exact(route))
                if route.provider == ExecutionProvider::Metal =>
            {
                Self::cached_backend(
                    CachedBackendDeviceKey::Route(route.cache_key()),
                    move || Self::init_exact_gpu_backend(&route),
                )
            }
            _ => Self::cached_backend(CachedBackendDeviceKey::Metal, Self::init_metal_backend),
        }
    }

    pub(super) fn gpu() -> Result<Self, GgmlCpuGraphError> {
        crate::ggml_runtime::apply_vulkan_device_local_buffer_policy();
        match request_backend_override() {
            Some(RequestBackendPreference::Exact(route)) => {
                // Exact: pin one device, fail closed on miss/init failure, key
                // is exactly that route (no fallthrough, no key drift).
                Self::cached_backend(
                    CachedBackendDeviceKey::Route(route.cache_key()),
                    move || Self::init_exact_gpu_backend(&route),
                )
            }
            Some(RequestBackendPreference::Accelerated) | None => {
                // Preferred/Auto GPU lane: ranked Optimus fallthrough with
                // per-candidate cache keys (see preferred_gpu_backend).
                Self::preferred_gpu_backend()
            }
            Some(RequestBackendPreference::CpuOnly) => Err(GgmlCpuGraphError::ExecutionRoute(
                ExecutionRouteError::device_not_found(
                    "internal: gpu backend requested under CpuOnly preference",
                ),
            )),
        }
    }

    /// Return a thread-local cached backend of `key`, initializing it once via
    /// `init` on first use. The cache entry and every handed-out runner/session
    /// share one lifetime guard, so a backend cannot be freed while a persistent
    /// graph still retains its raw handle.
    ///
    /// The cached object retains no job pointer between compute calls. The
    /// compute-scoped cancellation API carries the current job's flag on the
    /// call stack, so reuse cannot inherit another job's cancellation.
    fn cached_backend(
        device_key: CachedBackendDeviceKey,
        init: impl FnOnce() -> Result<NonNull<c_void>, GgmlCpuGraphError>,
    ) -> Result<Self, GgmlCpuGraphError> {
        let key = CachedBackendKey::for_current_scope(device_key);
        if let Some((raw, private_memory_leases, lifetime)) = Self::cached_backend_lookup(&key) {
            return Ok(Self::from_shared_lifetime(
                raw,
                private_memory_leases,
                lifetime,
            ));
        }
        let raw = init()?;
        let (private_memory_leases, lifetime) = Self::cached_backend_insert(key, raw);
        Ok(Self::from_shared_lifetime(
            raw,
            private_memory_leases,
            lifetime,
        ))
    }

    /// Defensively re-checks `is_backend_poisoned` on every lookup (not just at
    /// the point of poisoning) so a poisoned handle can never be handed out,
    /// even if some future insert path forgets to consult the poison set.
    pub(super) fn cached_backend_lookup(
        key: &CachedBackendKey,
    ) -> Option<(
        NonNull<c_void>,
        Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
        Rc<GgmlBackendLifetime>,
    )> {
        let (raw, private_memory_leases, lifetime) =
            THREAD_BACKEND_CACHE_BY_KIND.with(|cache| {
                cache.borrow().get(key).map(|guard| {
                    (
                        guard.raw,
                        Rc::clone(&guard.private_memory_leases),
                        Rc::clone(&guard._lifetime),
                    )
                })
            })?;
        if is_backend_poisoned(raw) {
            mark_backend_poisoned_sticky(raw);
            return None;
        }
        Some((raw, private_memory_leases, lifetime))
    }

    pub(super) fn cached_backend_insert(
        key: CachedBackendKey,
        raw: NonNull<c_void>,
    ) -> (
        Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
        Rc<GgmlBackendLifetime>,
    ) {
        let private_memory_leases = Rc::new(RefCell::new(Vec::new()));
        let backend = match &key.device {
            CachedBackendDeviceKey::Metal => GgmlCpuGraphBackend::Metal,
            CachedBackendDeviceKey::Route(_) => GgmlCpuGraphBackend::Gpu,
        };
        let receipt_owner = crate::models::native_execution_services::current_runtime_receipts()
            .and_then(|collector| {
                let lane =
                    crate::models::native_execution_services::current_execution_lane_key(backend)
                        .receipt_projection(&collector)?;
                let descriptor = collector.owner_descriptor(
                    "ggml-backend-cache",
                    None,
                    Some("thread-affine-backend"),
                    Some(lane),
                )?;
                Some(collector.start_owner(
                    descriptor,
                    crate::models::native_execution_services::current_execution_cache_attempt_id(),
                ))
            });
        let lifetime = Rc::new(GgmlBackendLifetime {
            raw,
            private_memory_leases: Rc::clone(&private_memory_leases),
            _receipt_owner: receipt_owner,
        });
        THREAD_BACKEND_CACHE_BY_KIND.with(|cache| {
            cache.borrow_mut().insert(
                key,
                GgmlCachedBackendGuard {
                    raw,
                    private_memory_leases: Rc::clone(&private_memory_leases),
                    _lifetime: Rc::clone(&lifetime),
                },
            )
        });
        (private_memory_leases, lifetime)
    }

    /// Preferred/Auto GPU init with Optimus-aware ranked fallthrough.
    ///
    /// Invariant: the thread-local cache key is always the route of the device
    /// that actually initialized. If discrete GPU init fails, the next ranked
    /// candidate (e.g. iGPU) is tried and -- on success -- cached under *its*
    /// key, never under the preferred discrete key. Empty inventory or total
    /// init failure is typed fail-closed (no `init_best` retarget into a fake
    /// `unknown/accelerated` key).
    fn preferred_gpu_backend() -> Result<Self, GgmlCpuGraphError> {
        let devices = ggml_available_devices();
        let inventory = enumerate_compute_devices_from_ggml(&devices);
        let ranked = ranked_preferred_accelerated_devices(&inventory);
        if ranked.is_empty() {
            record_device_unavailable("gpu-backend/route", "no accelerated device is available");
            return Err(GgmlCpuGraphError::ExecutionRoute(
                ExecutionRouteError::AcceleratedUnavailable,
            ));
        }

        let mut last_init_error: Option<GgmlCpuGraphError> = None;
        for candidate in ranked {
            let route = candidate.to_resolved_route();
            let key = CachedBackendKey::for_current_scope(CachedBackendDeviceKey::Route(
                route.cache_key(),
            ));
            if let Some((raw, private_memory_leases, lifetime)) = Self::cached_backend_lookup(&key)
            {
                return Ok(Self::from_shared_lifetime(
                    raw,
                    private_memory_leases,
                    lifetime,
                ));
            }
            match Self::init_route_gpu_device(&devices, &route) {
                Ok(raw) => {
                    let (private_memory_leases, lifetime) = Self::cached_backend_insert(key, raw);
                    return Ok(Self::from_shared_lifetime(
                        raw,
                        private_memory_leases,
                        lifetime,
                    ));
                }
                Err(error) => {
                    last_init_error = Some(error);
                }
            }
        }

        let error = last_init_error.unwrap_or(GgmlCpuGraphError::ExecutionRoute(
            ExecutionRouteError::AcceleratedUnavailable,
        ));
        record_device_unavailable("gpu-backend/init", error.to_string());
        Err(error)
    }

    pub(super) fn accelerators(policy: GgmlCpuGraphCpuAcceleratorPolicy) -> Vec<Self> {
        if matches!(policy, GgmlCpuGraphCpuAcceleratorPolicy::Disabled) {
            return Vec::new();
        }
        #[cfg(target_os = "macos")]
        {
            let raw = unsafe { ffi::ggml_backend_blas_init() };
            let Some(raw) = NonNull::new(raw) else {
                return Vec::new();
            };
            vec![Self::from_owned(raw, Rc::new(RefCell::new(Vec::new())))]
        }
        #[cfg(not(target_os = "macos"))]
        {
            Vec::new()
        }
    }

    fn init_metal_backend() -> Result<NonNull<c_void>, GgmlCpuGraphError> {
        let raw = unsafe { ffi::ggml_backend_init_best() };
        let Some(raw) = NonNull::new(raw) else {
            record_device_unavailable(
                "metal-backend/init",
                "best backend initialization returned null",
            );
            return Err(GgmlCpuGraphError::MetalBackendUnavailable {
                actual_backend: "<none>".to_string(),
            });
        };
        let name = backend_name(raw);
        let name_lower = name.to_ascii_lowercase();
        if !(name_lower.contains("metal") || name_lower.starts_with("mtl")) {
            unsafe { ffi::ggml_backend_free(raw.as_ptr()) };
            record_device_unavailable(
                "metal-backend/init",
                format!("best backend resolved to {name} instead of Metal"),
            );
            return Err(GgmlCpuGraphError::MetalBackendUnavailable {
                actual_backend: name,
            });
        }
        Ok(raw)
    }

    /// Exact pin: one inventory row only. Find miss -> DeviceNotFound.
    /// Initialize failure -> InitFailed. Never tries another card.
    fn init_exact_gpu_backend(
        route: &ResolvedExecutionRoute,
    ) -> Result<NonNull<c_void>, GgmlCpuGraphError> {
        crate::ggml_runtime::apply_vulkan_device_local_buffer_policy();
        let devices = ggml_available_devices();
        Self::init_route_gpu_device(&devices, route).inspect_err(|error| {
            record_device_unavailable("gpu-backend/exact-init", error.to_string());
        })
    }

    fn init_route_gpu_device(
        devices: &[crate::ggml_runtime::GgmlBackendDevice],
        route: &ResolvedExecutionRoute,
    ) -> Result<NonNull<c_void>, GgmlCpuGraphError> {
        let Some(device) = find_ggml_device_for_route(devices, route) else {
            let error =
                GgmlCpuGraphError::ExecutionRoute(ExecutionRouteError::device_not_found(format!(
                    "provider={} stable_id={} isolation_key={}",
                    route.provider.as_str(),
                    route.stable_id,
                    route.isolation_key()
                )));
            return Err(error);
        };
        match device.initialize() {
            Ok(backend) => Ok(backend.into_raw()),
            Err(GgmlRuntimeError::BackendUnavailable(name)) => {
                let error =
                    GgmlCpuGraphError::ExecutionRoute(ExecutionRouteError::init_failed(format!(
                        "provider={} stable_id={} backend={name}",
                        route.provider.as_str(),
                        route.stable_id
                    )));
                Err(error)
            }
            Err(GgmlRuntimeError::BackendPluginActivation(error)) => {
                let error =
                    GgmlCpuGraphError::ExecutionRoute(ExecutionRouteError::init_failed(format!(
                        "provider={} stable_id={} plugin_activation={error}",
                        route.provider.as_str(),
                        route.stable_id
                    )));
                Err(error)
            }
        }
    }

    pub(super) fn set_n_threads(&self, n_threads: usize) -> Result<(), GgmlCpuGraphError> {
        let n_threads = validate_cpu_thread_count(n_threads)?;
        // Set threads through the backend registry's proc-address table, not the
        // ggml_backend_cpu_set_n_threads symbol: under GGML_BACKEND_DL that symbol
        // lives in the loaded ggml-cpu plugin and is not linked into the host.
        // Works for static builds too; a no-op if the backend lacks the tunable.
        backend_set_n_threads(self.raw, n_threads)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn set_n_threads_if_supported(
        &self,
        n_threads: usize,
    ) -> Result<(), GgmlCpuGraphError> {
        let n_threads = validate_cpu_thread_count(n_threads)?;
        let name = backend_name(self.raw).to_ascii_lowercase();
        if name.contains("blas") {
            unsafe { ffi::ggml_backend_blas_set_n_threads(self.raw.as_ptr(), n_threads) };
        }
        Ok(())
    }

    pub(super) fn name(&self) -> String {
        backend_name(self.raw)
    }
}

pub(super) fn validate_cpu_thread_count(n_threads: usize) -> Result<c_int, GgmlCpuGraphError> {
    match n_threads {
        0 => Err(GgmlCpuGraphError::InvalidThreadCount),
        1..=GGML_MAX_N_THREADS => Ok(n_threads as c_int),
        _ => Err(GgmlCpuGraphError::ThreadCountOutOfRange { n_threads }),
    }
}

/// Set a backend's thread count via the registry proc-address table — the only
/// mechanism that works under `GGML_BACKEND_DL`, where
/// `ggml_backend_cpu_set_n_threads` lives in the loaded ggml-cpu plugin rather
/// than the linked core. No-op if the backend's device/registry does not expose
/// the `ggml_backend_set_n_threads` tunable. Works for static builds too.
fn backend_set_n_threads(
    backend: NonNull<c_void>,
    n_threads: c_int,
) -> Result<(), GgmlCpuGraphError> {
    let status =
        unsafe { ffi::ggml_backend_set_n_threads_if_supported(backend.as_ptr(), n_threads) };
    if status == ffi::GGML_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(GgmlCpuGraphError::ComputeFailed { status })
    }
}

/// True when `backend` still resolves to a device. A live ggml backend always
/// has one; a null device means the backend is no longer usable (for example,
/// after a device-fatal native transition). Cached runners and persistent
/// sessions share the cache entry's lifetime owner, so cache teardown alone
/// cannot leave a non-owning guard pointing at freed memory.
/// `ggml_backend_alloc_ctx_tensors` dereferences the device unconditionally and
/// `GGML_ASSERT(device)`-aborts the whole daemon on null, so buffer allocation
/// fails closed here (typed error, propagated up the graph builder) instead.
pub(super) fn backend_device_present(backend: NonNull<c_void>) -> bool {
    !unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) }.is_null()
}

pub(super) fn ensure_backend_device_present(
    backend: NonNull<c_void>,
) -> Result<(), GgmlCpuGraphError> {
    if backend_device_present(backend) {
        Ok(())
    } else {
        record_device_unavailable(
            "backend-device",
            "live backend handle no longer resolves to a device",
        );
        Err(GgmlCpuGraphError::BackendDeviceUnavailable)
    }
}

pub(super) fn backend_name(backend: NonNull<c_void>) -> String {
    let raw_name = unsafe { ffi::ggml_backend_name(backend.as_ptr()) };
    cstr_lossy(raw_name)
}

/// Full immutable device facts captured once when the backend handle becomes a
/// runner. Per-compute attestation uses [`backend_provider_and_stable_id`]
/// instead of rebuilding these owned strings on every token.
pub(super) fn backend_actual_device_facts(
    backend: NonNull<c_void>,
) -> Result<
    (
        ExecutionProvider,
        String,
        crate::ggml_runtime::GgmlActualDeviceFacts,
    ),
    GgmlCpuGraphError,
> {
    ensure_backend_device_present(backend)?;
    let device = NonNull::new(unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) })
        .expect("device presence was checked immediately above");
    let mut props = ffi::GgmlBackendDevProps {
        name: ptr::null(),
        description: ptr::null(),
        memory_free: 0,
        memory_total: 0,
        type_: 0,
        device_id: ptr::null(),
        caps: ffi::GgmlBackendDevCaps::default(),
    };
    unsafe { ffi::ggml_backend_dev_get_props(device.as_ptr(), &mut props) };
    let name = bounded_device_fact(props.name, 128);
    let description = bounded_device_fact(props.description, 256);
    let provider_device_id = {
        let value = bounded_device_fact(props.device_id, 128);
        (!value.is_empty()).then_some(value)
    };
    let device_type = match props.type_ {
        ffi::GGML_BACKEND_DEVICE_TYPE_CPU => "cpu".to_string(),
        ffi::GGML_BACKEND_DEVICE_TYPE_GPU => "gpu".to_string(),
        ffi::GGML_BACKEND_DEVICE_TYPE_IGPU => "integrated_gpu".to_string(),
        ffi::GGML_BACKEND_DEVICE_TYPE_ACCEL => "accelerator".to_string(),
        ffi::GGML_BACKEND_DEVICE_TYPE_META => "meta".to_string(),
        unknown => format!("unknown:{unknown}"),
    };
    let provider = ExecutionProvider::from_backend_name(&name);
    let actual_device = crate::ggml_runtime::GgmlActualDeviceFacts {
        device_type,
        name: name.clone(),
        description,
        provider_device_id,
        pci_vendor_id: unsafe { crate::ggml_runtime::backend::device_pci_vendor_id(device) },
    };
    Ok((provider, name, actual_device))
}

/// Lightweight route identity read from the initialized backend's device
/// handle. A matching live name stays borrowed all the way through provider
/// parsing and stable-id comparison; only the drift/error path constructs the
/// owned actual stable id carried by [`GgmlCpuGraphError::RunnerIdentityChanged`].
fn backend_provider_and_stable_id(
    backend: NonNull<c_void>,
    expected_stable_id: &str,
) -> Result<(ExecutionProvider, Option<String>), GgmlCpuGraphError> {
    ensure_backend_device_present(backend)?;
    let device = NonNull::new(unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) })
        .expect("device presence was checked immediately above");
    let raw_name = unsafe { ffi::ggml_backend_dev_name(device.as_ptr()) };
    let name = if raw_name.is_null() {
        ""
    } else {
        match unsafe { CStr::from_ptr(raw_name) }.to_str() {
            Ok(name) => bounded_trimmed_device_fact(name, 128),
            Err(_) => {
                let name = bounded_device_fact(raw_name, 128);
                return Ok((
                    execution_provider_from_borrowed_backend_name(&name),
                    Some(name),
                ));
            }
        }
    };
    let provider = execution_provider_from_borrowed_backend_name(name);
    let drifted_stable_id = (name != expected_stable_id).then(|| name.to_string());
    Ok((provider, drifted_stable_id))
}

pub(super) fn execution_provider_from_borrowed_backend_name(name: &str) -> ExecutionProvider {
    let name = name.trim().as_bytes();
    if name.is_empty() {
        return ExecutionProvider::Unknown;
    }
    if ascii_starts_with_ignore_case(name, b"cpu") {
        return ExecutionProvider::Cpu;
    }
    if ascii_contains_ignore_case(name, b"metal") || ascii_starts_with_ignore_case(name, b"mtl") {
        return ExecutionProvider::Metal;
    }
    if ascii_starts_with_ignore_case(name, b"cuda") {
        return ExecutionProvider::Cuda;
    }
    if ascii_starts_with_ignore_case(name, b"hip") || ascii_starts_with_ignore_case(name, b"rocm") {
        return ExecutionProvider::Hip;
    }
    if ascii_starts_with_ignore_case(name, b"vulkan") || ascii_starts_with_ignore_case(name, b"vk")
    {
        return ExecutionProvider::Vulkan;
    }
    if ascii_contains_ignore_case(name, b"blas") || ascii_contains_ignore_case(name, b"accel") {
        return ExecutionProvider::Accelerator;
    }
    ExecutionProvider::Unknown
}

fn ascii_starts_with_ignore_case(value: &[u8], prefix: &[u8]) -> bool {
    value
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn ascii_contains_ignore_case(value: &[u8], needle: &[u8]) -> bool {
    value
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

fn bounded_trimmed_device_fact(value: &str, max_chars: usize) -> &str {
    let value = value.trim();
    let end = value
        .char_indices()
        .nth(max_chars)
        .map_or(value.len(), |(index, _)| index);
    &value[..end]
}

fn bounded_device_fact(value: *const std::ffi::c_char, max_chars: usize) -> String {
    if value.is_null() {
        return String::new();
    }
    let value = unsafe { CStr::from_ptr(value) }.to_string_lossy();
    bounded_trimmed_device_fact(&value, max_chars).to_string()
}

pub(super) fn attest_runner_execution_identity(
    backend: NonNull<c_void>,
    backend_kind: GgmlCpuGraphBackend,
    backend_name: &str,
    identity: &GgmlRunnerExecutionIdentity,
    scheduler_enabled: bool,
) -> Result<(), GgmlCpuGraphError> {
    let (actual_provider, drifted_stable_id) =
        backend_provider_and_stable_id(backend, &identity.actual_stable_device_id)?;
    if actual_provider != identity.actual_provider
        || drifted_stable_id.is_some()
        || scheduler_enabled != identity.scheduler_enabled
    {
        return Err(GgmlCpuGraphError::RunnerIdentityChanged {
            expected_provider: identity.actual_provider.as_str().to_string(),
            expected_stable_id: identity.actual_stable_device_id.clone(),
            expected_scheduler: identity.scheduler_enabled,
            actual_provider: actual_provider.as_str().to_string(),
            actual_stable_id: drifted_stable_id
                .unwrap_or_else(|| identity.actual_stable_device_id.clone()),
            actual_scheduler: scheduler_enabled,
        });
    }
    let placement = crate::models::native_execution_services::current_execution_placement();
    if placement != identity.placement {
        return Err(GgmlCpuGraphError::RunnerPlacementChanged {
            expected: identity.placement,
            actual: placement,
        });
    }
    crate::models::native_execution_services::attest_current_exact_accelerated_backend(
        backend_kind,
        actual_provider,
        &identity.actual_stable_device_id,
        scheduler_enabled,
    )?;
    crate::models::native_execution_services::record_current_execution_backend_observation(
        backend.as_ptr() as usize,
        backend_kind,
        backend_name,
        actual_provider,
        &identity.actual_stable_device_id,
        identity.actual_device.as_ref(),
        scheduler_enabled,
    );
    if crate::models::native_execution_services::current_execution_observation_sink().is_some() {
        crate::ggml_runtime::backend_memory::record_backend_memory_probe(
            backend.as_ptr(),
            crate::ggml_runtime::backend_memory::BackendMemoryLifecyclePoint::BackendInitialized,
        );
    }
    Ok(())
}

/// Stable backend identity retained in native quote evidence and diagnostics.
/// Device-local admission itself never falls back to this provider-local key:
/// its native domain must expose a canonical physical token or fail closed, so
/// CUDA/HIP/Vulkan views of one GPU cannot enter separate broker accounts.
pub(super) fn backend_memory_identity(
    backend: NonNull<c_void>,
) -> Result<PhysicalDeviceKey, GgmlCpuGraphError> {
    ensure_backend_device_present(backend)?;
    let device = NonNull::new(unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) })
        .expect("device presence was checked immediately above");
    let mut props = ffi::GgmlBackendDevProps {
        name: ptr::null(),
        description: ptr::null(),
        memory_free: 0,
        memory_total: 0,
        type_: 0,
        device_id: ptr::null(),
        caps: ffi::GgmlBackendDevCaps::default(),
    };
    unsafe { ffi::ggml_backend_dev_get_props(device.as_ptr(), &mut props) };
    let name = cstr_lossy(props.name);
    let provider = ExecutionProvider::from_backend_name(&name);
    let stable_id = if props.device_id.is_null() {
        name.as_str()
    } else {
        let value = unsafe { CStr::from_ptr(props.device_id) }.to_string_lossy();
        if value.trim().is_empty() {
            name.as_str()
        } else {
            return PhysicalDeviceKey::new(format!("{}:{}", provider.as_str(), value.trim()))
                .map_err(|source| GgmlCpuGraphError::MemoryAdmission {
                    operation: "backend-identity",
                    reason: source.to_string(),
                });
        }
    };
    PhysicalDeviceKey::new(format!("{}:{stable_id}", provider.as_str())).map_err(|source| {
        GgmlCpuGraphError::MemoryAdmission {
            operation: "backend-identity",
            reason: source.to_string(),
        }
    })
}

pub(super) fn cstr_lossy(raw_name: *const std::ffi::c_char) -> String {
    if raw_name.is_null() {
        return "<unknown>".to_string();
    }
    unsafe { CStr::from_ptr(raw_name) }
        .to_string_lossy()
        .into_owned()
}

pub(super) fn ggml_op_is_metadata_only(op: &str) -> bool {
    matches!(op, "NONE" | "RESHAPE" | "VIEW" | "PERMUTE" | "TRANSPOSE")
}

impl Drop for GgmlBackendLifetime {
    fn drop(&mut self) {
        let status = unsafe { ffi::ggml_backend_free_status(self.raw.as_ptr()) };
        if status != ffi::GGML_STATUS_SUCCESS {
            for lease in self.private_memory_leases.borrow().iter() {
                lease.quarantine();
            }
        }
    }
}
