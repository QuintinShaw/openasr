use super::backend::{GgmlBackendGuard, backend_memory_identity};
use super::memory::{memory_admission_error, memory_admission_failure, record_device_unavailable};
use super::{
    AllocationLifetime, Arc, AtomicBool, BTreeMap, BackendMemoryAbi, BackendReleaseProof, Cell,
    GgmlCpuGraphBackend, GgmlCpuGraphError, Mutex, NativeBackendPrivateMemoryError,
    NativeBackendPrivateMemoryLease, NativeMemoryClaimSemantics, NativeOwnerAttachedMemoryLease,
    NativeQuotedBackendGroup, NonNull, Ordering, PhaseSet, Rc, RefCell, c_int, c_void, ffi, ptr,
};

#[derive(Clone)]
pub(super) struct GgmlBackendSchedulerGuard {
    pub(super) raw: NonNull<c_void>,
    pub(super) memory_owner: GgmlSchedulerMemoryOwner,
    lifetime: Rc<GgmlBackendSchedulerLifetime>,
}

struct GgmlBackendSchedulerLifetime {
    raw: NonNull<c_void>,
    memory_owner: GgmlSchedulerMemoryOwner,
    released: Cell<bool>,
}

pub(super) type GgmlBackendPrivateLeaseOwner = Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>;

/// Shared Rust-side ownership for native allocations retained by a scheduler
/// or by any backend participating in one scheduler plan. Builders only clone
/// the Arcs; the scheduler/backend guards remain the actual lifetime owners.
#[derive(Clone)]
pub(super) struct GgmlSchedulerMemoryOwner {
    pub(super) backend_private_leases: BTreeMap<usize, GgmlBackendPrivateLeaseOwner>,
    pub(super) scheduler_private_leases: Rc<RefCell<Vec<NativeBackendPrivateMemoryLease>>>,
    pub(super) scheduler_leases: Arc<Mutex<Vec<NativeOwnerAttachedMemoryLease>>>,
    /// Process-local cgraph address whose tensor bindings currently belong to
    /// this scheduler's single graph allocation. Scheduler use is thread-bound,
    /// so `Rc<Cell<_>>` preserves that ownership contract without pretending
    /// the raw native graph can be synchronized across threads.
    pub(super) active_graph_address: Rc<Cell<Option<usize>>>,
    pub(super) poisoned: Arc<AtomicBool>,
}

impl GgmlSchedulerMemoryOwner {
    pub(super) fn retain_scheduler_growth(&self, lease: NativeOwnerAttachedMemoryLease) {
        let mut leases = self
            .scheduler_leases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // A graph rebind still needs admission and native commit, but a covered
        // zero delta has no new gallocr allocation to pin until scheduler drop.
        if !leases.iter().rev().any(|resident| {
            lease
                .reservation()
                .is_zero_growth_rebind_of(resident.reservation())
        }) {
            leases.push(lease);
        }
    }

    pub(super) fn release_scheduler_leases_after_native_recovery(&self) {
        self.active_graph_address.set(None);
        self.scheduler_leases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn quarantine_scheduler_leases_after_failed_native_release(&self) {
        self.poisoned.store(true, Ordering::Release);
        self.active_graph_address.set(None);
        let mut leases = self
            .scheduler_leases
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for lease in leases.iter_mut() {
            lease.quarantine();
        }
    }

    pub(super) fn finalize_pending_backend_private_leases(
        &self,
    ) -> Result<(), NativeBackendPrivateMemoryError> {
        for owner in self.backend_private_leases.values() {
            let leases = owner.borrow().clone();
            for lease in leases {
                if lease.is_pending() {
                    lease.finalize_pending()?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn private_leases(&self) -> Vec<NativeBackendPrivateMemoryLease> {
        self.scheduler_private_leases.borrow().clone()
    }

    pub(super) fn detach_private_leases(&self, released: &[NativeBackendPrivateMemoryLease]) {
        for owner in self.backend_private_leases.values() {
            owner.borrow_mut().retain(|candidate| {
                !released
                    .iter()
                    .any(|lease| candidate.shares_reservation_with(lease))
            });
        }
        self.scheduler_private_leases
            .borrow_mut()
            .retain(|candidate| {
                !released
                    .iter()
                    .any(|lease| candidate.shares_reservation_with(lease))
            });
    }

    pub(super) fn retain_private_leases_for_retry(
        &self,
        retained: &[NativeBackendPrivateMemoryLease],
    ) {
        let mut tracked = self.scheduler_private_leases.borrow_mut();
        for lease in retained {
            if !tracked
                .iter()
                .any(|candidate| candidate.shares_reservation_with(lease))
            {
                tracked.push(lease.clone());
            }
        }
    }
}

pub(super) fn filter_scheduler_request_batches(
    batches: &[(ffi::GgmlBackendRaw, Vec<ffi::GgmlBackendMemoryRequestV1>)],
    kind: u32,
) -> Vec<(ffi::GgmlBackendRaw, Vec<ffi::GgmlBackendMemoryRequestV1>)> {
    batches
        .iter()
        .filter_map(|(backend, requests)| {
            let requests = requests
                .iter()
                .copied()
                .filter(|request| request.kind == kind)
                .collect::<Vec<_>>();
            (!requests.is_empty()).then_some((*backend, requests))
        })
        .collect()
}

pub(super) fn filter_scheduler_engine_request_batches(
    batches: &[(ffi::GgmlBackendRaw, Vec<ffi::GgmlBackendMemoryRequestV1>)],
) -> Vec<(ffi::GgmlBackendRaw, Vec<ffi::GgmlBackendMemoryRequestV1>)> {
    batches
        .iter()
        .filter_map(|(backend, requests)| {
            let requests = requests
                .iter()
                .copied()
                .filter(|request| {
                    matches!(
                        request.kind,
                        ffi::GGML_BACKEND_MEMORY_REQUEST_BUFFER
                            | ffi::GGML_BACKEND_MEMORY_REQUEST_TRANSFER
                    )
                })
                .collect::<Vec<_>>();
            (!requests.is_empty()).then_some((*backend, requests))
        })
        .collect()
}

pub(super) fn quote_scheduler_groups(
    operation: &'static str,
    batches: &[(ffi::GgmlBackendRaw, Vec<ffi::GgmlBackendMemoryRequestV1>)],
) -> Result<Vec<NativeQuotedBackendGroup>, GgmlCpuGraphError> {
    batches
        .iter()
        .enumerate()
        .map(|(index, (backend, requests))| {
            let backend = NonNull::new(*backend).ok_or_else(|| {
                memory_admission_failure(operation, "scheduler plan returned a null backend")
            })?;
            let abi = unsafe { BackendMemoryAbi::from_backend(backend.as_ptr()) }
                .map_err(|source| memory_admission_error(operation, source.into()))?;
            let request_semantics = requests
                .iter()
                .map(|request| {
                    (
                        request.request_id,
                        NativeMemoryClaimSemantics {
                            resource_id: format!(
                                "{operation}-backend-{index}-request-{}",
                                request.request_id
                            ),
                            lifetime: AllocationLifetime::RunnerRetainedHighWater,
                            phases: PhaseSet::ALL,
                        },
                    )
                })
                .collect::<BTreeMap<_, _>>();
            let shared_semantics = NativeMemoryClaimSemantics {
                resource_id: format!("{operation}-backend-{index}-shared"),
                lifetime: AllocationLifetime::RunnerRetainedHighWater,
                phases: PhaseSet::ALL,
            };
            NativeQuotedBackendGroup::quote(
                format!("{operation}-{index}"),
                backend_memory_identity(backend)?,
                abi,
                requests.clone(),
                request_semantics,
                shared_semantics,
            )
            .map_err(|source| memory_admission_error(operation, source))
        })
        .collect()
}

impl GgmlBackendSchedulerGuard {
    fn new(
        backends: &mut [ffi::GgmlBackendRaw],
        backend_private_leases: BTreeMap<usize, GgmlBackendPrivateLeaseOwner>,
        graph_size: usize,
    ) -> Result<Self, GgmlCpuGraphError> {
        let n_backends =
            c_int::try_from(backends.len()).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "backend scheduler backend count exceeds ggml int boundary",
            })?;
        let raw = unsafe {
            ffi::ggml_backend_sched_new(
                backends.as_mut_ptr(),
                ptr::null_mut(),
                n_backends,
                graph_size,
                false,
                true,
            )
        };
        NonNull::new(raw)
            .map(|raw| {
                let memory_owner = GgmlSchedulerMemoryOwner {
                    backend_private_leases,
                    scheduler_private_leases: Rc::new(RefCell::new(Vec::new())),
                    scheduler_leases: Arc::new(Mutex::new(Vec::new())),
                    active_graph_address: Rc::new(Cell::new(None)),
                    poisoned: Arc::new(AtomicBool::new(false)),
                };
                Self {
                    raw,
                    memory_owner: memory_owner.clone(),
                    lifetime: Rc::new(GgmlBackendSchedulerLifetime {
                        raw,
                        memory_owner,
                        released: Cell::new(false),
                    }),
                }
            })
            .ok_or_else(|| {
                record_device_unavailable("scheduler-init", "ggml_backend_sched_new returned null");
                GgmlCpuGraphError::BackendSchedulerInitFailed
            })
    }
}

pub(super) fn build_graph_scheduler(
    backend_kind: GgmlCpuGraphBackend,
    backend: &GgmlBackendGuard,
    scheduler_accel_backends: &[GgmlBackendGuard],
    scheduler_cpu_fallback: Option<&GgmlBackendGuard>,
    graph_size: usize,
) -> Result<GgmlBackendSchedulerGuard, GgmlCpuGraphError> {
    let mut backends = Vec::new();
    let mut backend_private_leases = BTreeMap::new();
    if matches!(
        backend_kind,
        GgmlCpuGraphBackend::Metal | GgmlCpuGraphBackend::Gpu
    ) {
        backends.push(backend.raw.as_ptr());
        backend_private_leases.insert(
            backend.raw.as_ptr() as usize,
            Rc::clone(&backend.private_memory_leases),
        );
    }
    for accel in scheduler_accel_backends {
        backends.push(accel.raw.as_ptr());
        backend_private_leases.insert(
            accel.raw.as_ptr() as usize,
            Rc::clone(&accel.private_memory_leases),
        );
    }
    if matches!(backend_kind, GgmlCpuGraphBackend::Cpu) {
        backends.push(backend.raw.as_ptr());
        backend_private_leases.insert(
            backend.raw.as_ptr() as usize,
            Rc::clone(&backend.private_memory_leases),
        );
    }
    if let Some(cpu) = scheduler_cpu_fallback {
        backends.push(cpu.raw.as_ptr());
        backend_private_leases.insert(
            cpu.raw.as_ptr() as usize,
            Rc::clone(&cpu.private_memory_leases),
        );
    }
    GgmlBackendSchedulerGuard::new(&mut backends, backend_private_leases, graph_size)
}

impl GgmlBackendSchedulerGuard {
    pub(super) fn has_dependent_handles(&self) -> bool {
        Rc::strong_count(&self.lifetime) > 1
    }

    pub(super) fn release_native(&mut self) -> BackendReleaseProof {
        if self.has_dependent_handles() {
            return BackendReleaseProof::NotRequired;
        }
        self.lifetime.release_native()
    }
}

impl GgmlBackendSchedulerLifetime {
    fn release_native(&self) -> BackendReleaseProof {
        if self.released.replace(true) {
            return BackendReleaseProof::NotRequired;
        }
        let status = unsafe { ffi::ggml_backend_sched_free_status(self.raw.as_ptr()) };
        if status == ffi::GGML_STATUS_SUCCESS {
            BackendReleaseProof::Proven
        } else {
            self.memory_owner
                .quarantine_scheduler_leases_after_failed_native_release();
            BackendReleaseProof::Unproven
        }
    }
}

impl Drop for GgmlBackendSchedulerLifetime {
    fn drop(&mut self) {
        let _ = self.release_native();
    }
}
