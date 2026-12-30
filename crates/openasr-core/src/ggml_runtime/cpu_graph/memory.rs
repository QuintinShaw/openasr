use super::backend::{
    backend_memory_identity, backend_name, cstr_lossy, ensure_backend_device_present,
};
use super::runner::GgmlCpuStepBufferPool;
use super::{
    AllocationLifetime, BTreeMap, BackendMemoryAbi, BackendMemoryAbiError, BackendReleaseProof,
    ExecutionCandidateFailure, GgmlCpuGraphError, MemoryPlanningError, NativeEngineCommitFailure,
    NativeMemoryAdmissionError, NativeMemoryAdmissionPlan, NativeMemoryAllocation,
    NativeMemoryAllocationError, NativeMemoryClaimSemantics, NativeMemoryOwner,
    NativeQuotedBackendGroup, NonNull, PhaseSet, c_int, c_void, ffi,
    openasr_ggml_backend_buft_get_alloc_size, openasr_ggml_backend_buft_get_max_size, ptr,
};

pub(super) struct GgmlContextGuard {
    pub(super) raw: NonNull<c_void>,
    // Field order is load-bearing: `raw` is freed before the lease refunds
    // its committed SystemMemory bytes.
    _system_memory: crate::models::system_memory_owner::SystemMemoryOwner<()>,
    log_label: &'static str,
    log_bytes: usize,
}

fn log_ggml_contexts() -> bool {
    std::env::var_os("OPENASR_LOG_GGML_CONTEXTS").is_some()
}

fn log_ggml_context_event(op: &str, label: &str, bytes: usize, raw: NonNull<c_void>) {
    if !log_ggml_contexts() {
        return;
    }
    eprintln!(
        "ggml_context {op} label={label} bytes={bytes} ptr={raw:p}",
        raw = raw.as_ptr()
    );
}

impl GgmlContextGuard {
    pub(super) fn new(
        context_bytes: usize,
        resource_id: &'static str,
    ) -> Result<Self, GgmlCpuGraphError> {
        let system_memory = Self::reserve_system_memory(context_bytes, resource_id)?;
        let raw = unsafe {
            ffi::ggml_init(ffi::GgmlInitParams {
                mem_size: context_bytes,
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            })
        };
        let raw =
            NonNull::new(raw).ok_or(GgmlCpuGraphError::ContextInitFailed { context_bytes })?;
        log_ggml_context_event("alloc", resource_id, context_bytes, raw);
        Ok(Self {
            raw,
            _system_memory: system_memory,
            log_label: resource_id,
            log_bytes: context_bytes,
        })
    }

    pub(super) fn reserve_system_memory(
        context_bytes: usize,
        resource_id: &'static str,
    ) -> Result<crate::models::system_memory_owner::SystemMemoryOwner<()>, GgmlCpuGraphError> {
        let bytes =
            u64::try_from(context_bytes).map_err(|_| GgmlCpuGraphError::MemoryAdmission {
                operation: "ggml-metadata-context",
                reason: format!("metadata context '{resource_id}' exceeds u64"),
            })?;
        crate::models::system_memory_owner::SystemMemoryOwner::try_reserve_invocation(
            resource_id,
            bytes,
        )
        .map_err(|error| GgmlCpuGraphError::MemoryAdmission {
            operation: "ggml-metadata-context",
            reason: error.to_string(),
        })
    }

    #[cfg(test)]
    pub(super) fn mem_size(&self) -> usize {
        unsafe { ffi::ggml_get_mem_size(self.raw.as_ptr()) }
    }

    pub(super) fn from_raw(
        raw: NonNull<c_void>,
        system_memory: crate::models::system_memory_owner::SystemMemoryOwner<()>,
    ) -> Self {
        let bytes = unsafe { ffi::ggml_get_mem_size(raw.as_ptr()) };
        log_ggml_context_event("adopt", "ggml.loaded-weight-context", bytes, raw);
        Self {
            raw,
            _system_memory: system_memory,
            log_label: "ggml.loaded-weight-context",
            log_bytes: bytes,
        }
    }
}

impl Drop for GgmlContextGuard {
    fn drop(&mut self) {
        log_ggml_context_event("free", self.log_label, self.log_bytes, self.raw);
        unsafe { ffi::ggml_free(self.raw.as_ptr()) };
    }
}

pub(super) struct GgufContextGuard {
    pub(super) raw: NonNull<c_void>,
}

impl GgufContextGuard {
    pub(super) fn selected_weight_metadata(
        &self,
        prefix: &str,
        context_bytes: usize,
    ) -> Result<GgmlContextGuard, GgmlCpuGraphError> {
        // Same upper bound as the validated skeleton, one no-alloc tensor
        // per match at most. No pointers escape the original GGUF context.
        let selected = GgmlContextGuard::new(context_bytes, "ggml.selected-weight-context")?;
        let ctx = self.raw.as_ptr();
        let mut found = false;
        for id in 0..unsafe { ffi::gguf_get_n_tensors(ctx) } {
            let name = unsafe { ffi::gguf_get_tensor_name(ctx, id) };
            if !cstr_lossy(name).starts_with(prefix) {
                continue;
            }
            // SAFETY: id belongs to this live bounded parse. GGUF stores
            // GGML_MAX_DIMS extents (unused dimensions are 1) for every
            // tensor. Both the extents and the name are copied by ggml.
            unsafe {
                let ty = ffi::gguf_get_tensor_type(ctx, id);
                let ne = ffi::gguf_get_tensor_ne(ctx, id).cast::<[i64; 4]>();
                let [x, y, z, w] = *ne;
                let tensor = ffi::ggml_new_tensor_4d(selected.raw.as_ptr(), ty, x, y, z, w);
                if tensor.is_null() {
                    return Err(GgmlCpuGraphError::LoadedWeightContextFailed {
                        reason: "failed to create selected weight metadata".to_string(),
                    });
                }
                ffi::ggml_set_name(tensor, name);
            }
            found = true;
        }
        if !found {
            return Err(GgmlCpuGraphError::LoadedWeightContextFailed {
                reason: format!("no weights matching prefix '{prefix}'"),
            });
        }
        Ok(selected)
    }
}

impl Drop for GgufContextGuard {
    fn drop(&mut self) {
        unsafe { ffi::gguf_free(self.raw.as_ptr()) };
    }
}

/// Binds every not-yet-allocated tensor in `context` to backend memory,
/// reusing `pool`'s existing buffer when it already has enough capacity for
/// this step and only growing (by doubling) it when the step needs more. This
/// is the CPU per-token `ensure_backend_buffer` path's grow-to-fit
/// replacement for always calling `ggml_backend_alloc_ctx_tensors` (which
/// allocates a brand-new buffer, sized exactly for this step, every time).
///
/// Scoped by the caller to `GgmlCpuGraphBackend::Cpu` with no scheduler: the
/// CPU buffer type's `get_max_size` is unbounded (see ggml-backend.cpp), so a
/// single buffer can always hold the whole step -- the multi-buffer chunking
/// `ggml_backend_alloc_ctx_tensors_from_buft_impl` performs for buffer types
/// with a bounded `max_size` does not apply here and is intentionally not
/// replicated.
pub(super) fn bind_ctx_tensors_grow_to_fit(
    context: NonNull<c_void>,
    backend: NonNull<c_void>,
    pool: &mut GgmlCpuStepBufferPool,
) -> Result<(), GgmlCpuGraphError> {
    ensure_backend_device_present(backend)?;
    let buft = unsafe { ffi::ggml_backend_get_default_buffer_type(backend.as_ptr()) };
    let Some(buft) = NonNull::new(buft) else {
        return Err(backend_buffer_allocation_failure(backend_name(backend)));
    };
    let required = unsafe {
        ffi::ggml_backend_alloc_ctx_tensors_from_buft_size(context.as_ptr(), buft.as_ptr())
    };
    if required == 0 {
        // Nothing new to bind this step (e.g. a graph whose only roots are
        // already-allocated side effects) -- leave any pooled buffer as-is.
        return Ok(());
    }
    if pool.capacity_bytes < required {
        // Doubling growth amortizes the allocation count to O(log steps)
        // across a session whose required size grows step over step, instead
        // of the O(steps) alloc+free churn this pool replaces.
        let new_capacity = required.max(pool.capacity_bytes.saturating_mul(2));
        let buffer = GgmlBackendBufferGuard::allocate_sized(buft, backend, new_capacity)?;
        // ggml may round `new_capacity` up internally (allocator alignment);
        // track what it actually committed so a later step's capacity check
        // never reuses a buffer smaller than ggml believes it allocated.
        pool.capacity_bytes =
            unsafe { ffi::ggml_backend_buffer_get_size(buffer.raw().as_ptr()) }.max(new_capacity);
        pool.buffer = Some(buffer);
    }
    let buffer = pool
        .buffer
        .as_ref()
        .expect("capacity_bytes > 0 implies buffer is populated");
    bind_unallocated_context_tensors(context, buffer.raw(), "cpu-step-buffer-pool")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ContextBufferChunk {
    pub(super) requested_bytes: usize,
    pub(super) max_tensor_bytes: usize,
}

/// Pure counterpart of ggml-alloc.c's
/// `ggml_backend_alloc_ctx_tensors_from_buft_impl` packing loop. A bounded
/// buffer type (notably Vulkan) allocates one native buffer per chunk, so
/// quoting only the summed context bytes undercounts createBuffer alignment
/// and allocation overhead. This returns the exact native chunk boundaries.
pub(super) fn pack_context_buffer_chunks(
    alignment: usize,
    max_size: usize,
    tensor_alloc_sizes: impl IntoIterator<Item = usize>,
) -> Result<Vec<ContextBufferChunk>, GgmlCpuGraphError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgmlCpuGraphError::MemoryAdmission {
            operation: "context-buffer/measure",
            reason: format!("backend buffer alignment is invalid: {alignment}"),
        });
    }
    let mut chunks = Vec::new();
    let mut current_bytes = 0_usize;
    let mut current_max_tensor = 0_usize;
    for tensor_bytes in tensor_alloc_sizes {
        let padded = tensor_bytes
            .checked_add(alignment - 1)
            .map(|bytes| bytes & !(alignment - 1))
            .ok_or(GgmlCpuGraphError::MemoryAdmission {
                operation: "context-buffer/measure",
                reason: "aligned tensor allocation size overflowed usize".to_owned(),
            })?;
        let combined =
            current_bytes
                .checked_add(padded)
                .ok_or(GgmlCpuGraphError::MemoryAdmission {
                    operation: "context-buffer/measure",
                    reason: "context buffer chunk size overflowed usize".to_owned(),
                })?;
        if current_bytes > 0 && combined > max_size {
            chunks.push(ContextBufferChunk {
                requested_bytes: current_bytes,
                max_tensor_bytes: current_max_tensor,
            });
            current_bytes = padded;
            current_max_tensor = tensor_bytes;
        } else {
            current_bytes = combined;
            current_max_tensor = current_max_tensor.max(tensor_bytes);
        }
    }
    if current_bytes > 0 {
        chunks.push(ContextBufferChunk {
            requested_bytes: current_bytes,
            max_tensor_bytes: current_max_tensor,
        });
    }
    Ok(chunks)
}

fn measure_context_buffer_chunks(
    context: NonNull<c_void>,
    buft: NonNull<c_void>,
) -> Result<Vec<ContextBufferChunk>, GgmlCpuGraphError> {
    let alignment = unsafe { ffi::ggml_backend_buft_get_alignment(buft.as_ptr()) };
    let max_size = unsafe { openasr_ggml_backend_buft_get_max_size(buft.as_ptr()) };
    let mut sizes = Vec::new();
    let mut tensor_raw = unsafe { ffi::ggml_get_first_tensor(context.as_ptr()) };
    while let Some(tensor) = NonNull::new(tensor_raw) {
        let layout = unsafe { *(tensor.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
        if layout.data.is_null() && layout.view_src.is_null() {
            sizes.push(unsafe {
                openasr_ggml_backend_buft_get_alloc_size(buft.as_ptr(), tensor.as_ptr())
            });
        } else {
            // ggml keeps already-allocated tensors and views in the range walk
            // but charges them zero bytes.
            sizes.push(0);
        }
        tensor_raw = unsafe { ffi::ggml_get_next_tensor(context.as_ptr(), tensor.as_ptr()) };
    }
    pack_context_buffer_chunks(alignment, max_size, sizes)
}

/// Walks every tensor in `context` in declaration order and binds the ones
/// ggml has not already allocated (fresh leaves) or view-initialized (fresh
/// views) into `buffer`. Mirrors the four-way dispatch
/// `ggml_backend_alloc_ctx_tensors_from_buft_impl`'s `alloc_tensor_range`
/// helper (ggml-alloc.c) performs when it builds a brand-new buffer; the only
/// difference here is `buffer` may already be resident from a prior step, so
/// tensors bind at fresh offsets within it via a new `ggml_tallocr` rather
/// than the range always starting on freshly mapped memory.
fn bind_unallocated_context_tensors(
    context: NonNull<c_void>,
    buffer: NonNull<c_void>,
    operation: &'static str,
) -> Result<(), GgmlCpuGraphError> {
    let mut tallocr = unsafe { ffi::ggml_tallocr_new(buffer.as_ptr()) };
    let mut tensor_raw = unsafe { ffi::ggml_get_first_tensor(context.as_ptr()) };
    while let Some(tensor) = NonNull::new(tensor_raw) {
        let layout = unsafe { *(tensor.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
        let status = if layout.data.is_null() {
            if layout.view_src.is_null() {
                unsafe { ffi::ggml_tallocr_alloc(&mut tallocr, tensor.as_ptr()) }
            } else if layout.buffer.is_null() {
                unsafe { ffi::ggml_backend_view_init(tensor.as_ptr()) }
            } else {
                ffi::GGML_STATUS_SUCCESS
            }
        } else if !layout.view_src.is_null() && layout.buffer.is_null() {
            // View of a tensor that is itself already allocated (e.g. a
            // zero-copy-bound weight from `GgmlLoadedWeightContext`).
            unsafe { ffi::ggml_backend_view_init(tensor.as_ptr()) }
        } else {
            ffi::GGML_STATUS_SUCCESS
        };
        if status != ffi::GGML_STATUS_SUCCESS {
            return Err(backend_buffer_allocation_failure(operation));
        }
        tensor_raw = unsafe { ffi::ggml_get_next_tensor(context.as_ptr(), tensor.as_ptr()) };
    }
    Ok(())
}

pub(super) fn memory_admission_error(
    operation: &'static str,
    source: NativeMemoryAdmissionError,
) -> GgmlCpuGraphError {
    memory_admission_error_maybe(operation, source, true)
}

fn memory_admission_error_maybe(
    operation: &'static str,
    source: NativeMemoryAdmissionError,
    record_capacity: bool,
) -> GgmlCpuGraphError {
    if matches!(
        source,
        NativeMemoryAdmissionError::CanceledWhileWaitingForDomain
    ) {
        return GgmlCpuGraphError::Canceled;
    }
    let reason = source.to_string();
    let device_lost = matches!(
        &source,
        NativeMemoryAdmissionError::Abi(BackendMemoryAbiError::Status { status, .. })
            if *status == ffi::GGML_STATUS_DEVICE_LOST
                || *status == ffi::GGML_STATUS_BACKEND_POISONED
    ) || matches!(
        &source,
        NativeMemoryAdmissionError::UnhealthyBackend { health, .. }
            if *health == ffi::GGML_BACKEND_MEMORY_QUARANTINED
                || *health == ffi::GGML_BACKEND_MEMORY_DEVICE_LOST
    ) || matches!(
        &source,
        NativeMemoryAdmissionError::Planning(MemoryPlanningError::DeviceQuarantined { .. })
    );
    if device_lost {
        record_device_lost(operation, reason.clone());
        GgmlCpuGraphError::MemoryAdmission { operation, reason }
    } else {
        memory_admission_failure_maybe(operation, reason, record_capacity)
    }
}

pub(super) fn memory_admission_failure(
    operation: &'static str,
    reason: impl Into<String>,
) -> GgmlCpuGraphError {
    memory_admission_failure_maybe(operation, reason, true)
}

fn memory_admission_failure_maybe(
    operation: &'static str,
    reason: impl Into<String>,
    record_capacity: bool,
) -> GgmlCpuGraphError {
    let reason = reason.into();
    if record_capacity {
        record_capacity_failure(operation, reason.clone());
    }
    GgmlCpuGraphError::MemoryAdmission { operation, reason }
}

fn backend_buffer_allocation_failure(backend: impl Into<String>) -> GgmlCpuGraphError {
    let backend = backend.into();
    record_capacity_failure("backend-buffer/allocate", format!("backend={backend}"));
    GgmlCpuGraphError::BackendBufferAllocationFailed { backend }
}

pub(super) fn record_capacity_failure(operation: &'static str, detail: impl Into<String>) {
    crate::models::native_execution_services::record_current_execution_candidate_failure(
        ExecutionCandidateFailure::capacity(operation, detail),
    );
}

pub(super) fn record_device_unavailable(operation: &'static str, detail: impl Into<String>) {
    crate::models::native_execution_services::record_current_execution_candidate_failure(
        ExecutionCandidateFailure::device_unavailable(operation, detail),
    );
}

pub(super) fn record_device_lost(operation: &'static str, detail: impl Into<String>) {
    crate::models::native_execution_services::record_current_execution_candidate_failure(
        ExecutionCandidateFailure::device_lost(operation, detail),
    );
}

pub(super) struct GgmlRawBackendBufferGuard {
    pub(super) raw: NonNull<c_void>,
    pub(super) released: bool,
}

impl NativeMemoryOwner for GgmlRawBackendBufferGuard {
    fn release_native(&mut self) -> BackendReleaseProof {
        if self.released {
            return BackendReleaseProof::NotRequired;
        }
        self.released = true;
        let status = unsafe { ffi::ggml_backend_buffer_free_status(self.raw.as_ptr()) };
        if status == ffi::GGML_STATUS_SUCCESS {
            BackendReleaseProof::Proven
        } else {
            BackendReleaseProof::Unproven
        }
    }
}

impl Drop for GgmlRawBackendBufferGuard {
    fn drop(&mut self) {
        let _ = self.release_native();
    }
}

struct GgmlRawGraphAllocatorGuard {
    raw: NonNull<c_void>,
    released: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct GgmlGallocrCommitEvidence {
    pub(super) may_have_mutated: bool,
    pub(super) release_must_remain_unproven: bool,
}

pub(super) fn ggml_gallocr_commit_evidence(flags: u32) -> GgmlGallocrCommitEvidence {
    let known_mutation = flags & ffi::GGML_GALLOCR_MEASURE_COMMIT_MAY_HAVE_MUTATED != 0;
    let release_unproven = flags & ffi::GGML_GALLOCR_MEASURE_COMMIT_RELEASE_UNPROVEN != 0;
    let known_flags = ffi::GGML_GALLOCR_MEASURE_COMMIT_MAY_HAVE_MUTATED
        | ffi::GGML_GALLOCR_MEASURE_COMMIT_RELEASE_UNPROVEN;
    let has_unknown_flags = flags & !known_flags != 0;
    GgmlGallocrCommitEvidence {
        may_have_mutated: known_mutation || release_unproven || has_unknown_flags,
        release_must_remain_unproven: release_unproven || has_unknown_flags,
    }
}

impl GgmlRawGraphAllocatorGuard {
    fn new(buft: NonNull<c_void>) -> Result<Self, GgmlCpuGraphError> {
        NonNull::new(unsafe { ffi::ggml_gallocr_new(buft.as_ptr()) })
            .map(|raw| Self {
                raw,
                released: false,
            })
            .ok_or_else(|| {
                memory_admission_failure("direct-gallocr/create", "ggml_gallocr_new returned null")
            })
    }

    fn measure(
        &self,
        graph: NonNull<c_void>,
    ) -> Result<Vec<(NonNull<c_void>, u64, u64)>, GgmlCpuGraphError> {
        if !unsafe {
            ffi::ggml_gallocr_measure_n_v1(
                self.raw.as_ptr(),
                graph.as_ptr(),
                ptr::null(),
                ptr::null(),
            )
        } {
            return Err(memory_admission_failure(
                "direct-gallocr/measure",
                "ggml_gallocr_measure_n_v1 failed",
            ));
        }
        let count = unsafe { ffi::ggml_gallocr_measure_get_chunk_count_v1(self.raw.as_ptr()) };
        let mut chunks = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut buft = ptr::null_mut();
            let mut requested_bytes = 0_u64;
            let mut currently_allocated_bytes = 0_u64;
            if !unsafe {
                ffi::ggml_gallocr_measure_get_chunk_v1(
                    self.raw.as_ptr(),
                    index,
                    &mut buft,
                    &mut requested_bytes,
                    &mut currently_allocated_bytes,
                )
            } {
                return Err(memory_admission_failure(
                    "direct-gallocr/describe",
                    format!("ggml_gallocr_measure_get_chunk_v1 failed for chunk {index}"),
                ));
            }
            let buft = NonNull::new(buft).ok_or_else(|| {
                memory_admission_failure(
                    "direct-gallocr/describe",
                    format!("chunk {index} returned a null buffer type"),
                )
            })?;
            chunks.push((buft, requested_bytes, currently_allocated_bytes));
        }
        Ok(chunks)
    }

    fn commit_and_bind(
        &self,
        graph: NonNull<c_void>,
    ) -> Result<(), NativeEngineCommitFailure<GgmlCpuGraphError>> {
        let mut commit_flags = 0_u32;
        let commit_status =
            unsafe { ffi::ggml_gallocr_measure_commit_v2(self.raw.as_ptr(), &mut commit_flags) };
        if commit_status != ffi::GGML_STATUS_SUCCESS {
            let evidence = ggml_gallocr_commit_evidence(commit_flags);
            let failure = NativeEngineCommitFailure::new(
                memory_admission_failure(
                    "direct-gallocr/commit",
                    format!(
                        "ggml_gallocr_measure_commit_v2 failed with status {commit_status} flags=0x{commit_flags:x}"
                    ),
                ),
                commit_status,
                evidence.may_have_mutated,
            );
            return Err(if evidence.release_must_remain_unproven {
                failure.with_unproven_release()
            } else {
                failure
            });
        }
        let bind_status =
            unsafe { ffi::ggml_gallocr_alloc_graph_v2(self.raw.as_ptr(), graph.as_ptr()) };
        if bind_status != ffi::GGML_STATUS_SUCCESS {
            return Err(NativeEngineCommitFailure::new(
                memory_admission_failure(
                    "direct-gallocr/bind",
                    format!("ggml_gallocr_alloc_graph_v2 failed with status {bind_status}"),
                ),
                bind_status,
                true,
            ));
        }
        Ok(())
    }
}

impl NativeMemoryOwner for GgmlRawGraphAllocatorGuard {
    fn release_native(&mut self) -> BackendReleaseProof {
        if self.released {
            return BackendReleaseProof::NotRequired;
        }
        self.released = true;
        let status = unsafe { ffi::ggml_gallocr_free_status(self.raw.as_ptr()) };
        if status == ffi::GGML_STATUS_SUCCESS {
            BackendReleaseProof::Proven
        } else {
            BackendReleaseProof::Unproven
        }
    }
}

impl Drop for GgmlRawGraphAllocatorGuard {
    fn drop(&mut self) {
        let _ = self.release_native();
    }
}

enum GgmlGraphAllocatorOwnership {
    #[cfg(test)]
    Direct { _owner: GgmlRawGraphAllocatorGuard },
    Admitted {
        _owner: NativeMemoryAllocation<GgmlRawGraphAllocatorGuard>,
    },
}

pub(super) struct GgmlGraphAllocatorGuard {
    _ownership: GgmlGraphAllocatorOwnership,
    requested_bytes: u64,
}

impl GgmlGraphAllocatorGuard {
    pub(super) fn allocate(
        graph: NonNull<c_void>,
        backend: NonNull<c_void>,
    ) -> Result<Self, GgmlCpuGraphError> {
        ensure_backend_device_present(backend)?;
        let buft =
            NonNull::new(unsafe { ffi::ggml_backend_get_default_buffer_type(backend.as_ptr()) })
                .ok_or_else(|| {
                    memory_admission_failure(
                        "direct-gallocr/describe",
                        "backend returned no default buffer type",
                    )
                })?;
        let allocator = GgmlRawGraphAllocatorGuard::new(buft)?;
        let chunks = allocator.measure(graph)?;
        let requested_bytes = chunks.iter().try_fold(0_u64, |total, (_, requested, _)| {
            total.checked_add(*requested).ok_or_else(|| {
                memory_admission_failure(
                    "direct-gallocr/describe",
                    "graph allocation byte count overflowed u64",
                )
            })
        })?;

        let Some(broker) =
            crate::models::native_execution_services::current_native_execution_memory_broker()
        else {
            #[cfg(test)]
            {
                allocator
                    .commit_and_bind(graph)
                    .map_err(NativeEngineCommitFailure::into_source)?;
                return Ok(Self {
                    _ownership: GgmlGraphAllocatorOwnership::Direct { _owner: allocator },
                    requested_bytes,
                });
            }
            #[cfg(not(test))]
            {
                return Err(memory_admission_failure(
                    "direct-gallocr/broker",
                    "process-wide native execution memory broker is not installed",
                ));
            }
        };

        let semantics = NativeMemoryClaimSemantics {
            resource_id: "direct-graph-gallocr".to_owned(),
            lifetime: AllocationLifetime::SessionResident,
            phases: PhaseSet::ALL,
        };
        let mut request_semantics = BTreeMap::new();
        let mut requests = Vec::with_capacity(chunks.len());
        for (index, (buft, requested_bytes, currently_allocated_bytes)) in
            chunks.into_iter().enumerate()
        {
            let request_id = u64::try_from(index + 1).map_err(|_| {
                memory_admission_failure(
                    "direct-gallocr/describe",
                    "graph allocation chunk count exceeds u64",
                )
            })?;
            requests.push(ffi::GgmlBackendMemoryRequestV1 {
                kind: ffi::GGML_BACKEND_MEMORY_REQUEST_BUFFER,
                usage: ffi::GGML_BACKEND_BUFFER_USAGE_COMPUTE as u32,
                request_id,
                backend: backend.as_ptr(),
                buft: buft.as_ptr(),
                graph: graph.as_ptr(),
                requested_bytes,
                currently_allocated_bytes,
                ..Default::default()
            });
            request_semantics.insert(
                request_id,
                NativeMemoryClaimSemantics {
                    resource_id: format!("direct-graph-gallocr-chunk-{index}"),
                    ..semantics.clone()
                },
            );
        }
        let abi = unsafe { BackendMemoryAbi::from_backend(backend.as_ptr()) }
            .map_err(|source| memory_admission_error("direct-gallocr/describe", source.into()))?;
        let group = NativeQuotedBackendGroup::quote(
            "direct-gallocr",
            backend_memory_identity(backend)?,
            abi,
            requests,
            request_semantics,
            semantics,
        )
        .map_err(|source| memory_admission_error("direct-gallocr/quote", source))?;
        let transaction = NativeMemoryAdmissionPlan::from_groups(vec![group])
            .and_then(|plan| {
                plan.try_reserve(
                    &broker,
                    crate::models::native_execution_services::current_memory_reservation_cohort_id(
                    ),
                )
            })
            .map_err(|source| memory_admission_error("direct-gallocr/reserve", source))?;
        let allocation = transaction
            .commit_prepared_engine_owner_with(allocator, |allocator| {
                allocator.commit_and_bind(graph)
            })
            .map_err(|error| match error {
                NativeMemoryAllocationError::NativeCommit { source, .. } => source,
                NativeMemoryAllocationError::PostAllocationStats { source, .. } => {
                    memory_admission_error("direct-gallocr/reconcile", source)
                }
                other => memory_admission_failure("direct-gallocr/commit", other.to_string()),
            })?;
        Ok(Self {
            _ownership: GgmlGraphAllocatorOwnership::Admitted { _owner: allocation },
            requested_bytes,
        })
    }

    pub(super) fn requested_bytes(&self) -> u64 {
        self.requested_bytes
    }

    pub(super) fn record_receipt_reuse(&self) {
        match &self._ownership {
            #[cfg(test)]
            GgmlGraphAllocatorOwnership::Direct { .. } => {}
            GgmlGraphAllocatorOwnership::Admitted { _owner } => _owner.record_receipt_reuse(),
        }
    }
}

enum GgmlBackendBufferOwnership {
    /// Low-level tests and internal helpers may run outside an explicitly
    /// injected native service root. Production dispatch never takes this
    /// lane because it always installs the process-wide broker first.
    #[cfg(test)]
    Direct(GgmlRawBackendBufferGuard),
    Admitted(NativeMemoryAllocation<GgmlRawBackendBufferGuard>),
}

pub(super) struct GgmlBackendBufferGuard {
    ownership: GgmlBackendBufferOwnership,
}

impl GgmlBackendBufferGuard {
    pub(super) fn allocate(
        context: NonNull<c_void>,
        backend: NonNull<c_void>,
    ) -> Result<Self, GgmlCpuGraphError> {
        Self::allocate_context_buffer(
            context,
            backend,
            ffi::GGML_BACKEND_BUFFER_USAGE_COMPUTE,
            NativeMemoryClaimSemantics {
                resource_id: "direct-graph-buffer".to_owned(),
                lifetime: AllocationLifetime::StepTransient,
                phases: PhaseSet::ALL,
            },
        )
    }

    pub(super) fn allocate_weights(
        context: NonNull<c_void>,
        backend: NonNull<c_void>,
    ) -> Result<Self, GgmlCpuGraphError> {
        Self::allocate_context_buffer(
            context,
            backend,
            ffi::GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
            NativeMemoryClaimSemantics {
                resource_id: "pack-weight-buffer".to_owned(),
                lifetime: AllocationLifetime::PackShared,
                phases: PhaseSet::ALL,
            },
        )
    }

    pub(super) fn allocate_with_usage(
        context: NonNull<c_void>,
        backend: NonNull<c_void>,
        usage: c_int,
    ) -> Result<Self, GgmlCpuGraphError> {
        Self::allocate_context_buffer(
            context,
            backend,
            usage,
            NativeMemoryClaimSemantics {
                resource_id: "static-tensor-arena".to_owned(),
                lifetime: AllocationLifetime::SessionResident,
                phases: PhaseSet::ALL,
            },
        )
    }

    /// Allocates an empty buffer of exactly `size` bytes from `buft`, with no
    /// tensors bound yet -- used by the CPU step-buffer pool to grow to a
    /// chosen capacity; tensors are bound into it afterwards via
    /// `ggml_tallocr`. Mirrors `alloc_tensor_range` (ggml-alloc.c), the same
    /// call `ggml_backend_alloc_ctx_tensors` itself makes internally.
    fn allocate_sized(
        buft: NonNull<c_void>,
        backend: NonNull<c_void>,
        size: usize,
    ) -> Result<Self, GgmlCpuGraphError> {
        let operation = "cpu-step-buffer";
        let native_allocate = || {
            let raw = unsafe { ffi::ggml_backend_buft_alloc_buffer(buft.as_ptr(), size) };
            NonNull::new(raw)
                .map(|raw| GgmlRawBackendBufferGuard {
                    raw,
                    released: false,
                })
                .ok_or_else(|| backend_buffer_allocation_failure(operation))
        };
        let request = ffi::GgmlBackendMemoryRequestV1 {
            kind: ffi::GGML_BACKEND_MEMORY_REQUEST_BUFFER,
            usage: ffi::GGML_BACKEND_BUFFER_USAGE_COMPUTE as u32,
            request_id: 1,
            backend: backend.as_ptr(),
            buft: buft.as_ptr(),
            max_tensor_bytes: 0,
            requested_bytes: u64::try_from(size).map_err(|_| {
                GgmlCpuGraphError::MemoryAdmission {
                    operation,
                    reason: "step buffer bytes exceed u64".to_owned(),
                }
            })?,
            ..Default::default()
        };
        allocate_native_buffer_with_admission(
            operation,
            backend,
            request,
            NativeMemoryClaimSemantics {
                resource_id: format!("{operation}-pool"),
                lifetime: AllocationLifetime::SessionResident,
                phases: PhaseSet::range(
                    crate::device::execution_memory::ExecutionPhase::DecoderPrefill,
                    crate::device::execution_memory::ExecutionPhase::DecoderStep,
                ),
            },
            true,
            native_allocate,
        )
    }

    pub(super) fn record_receipt_reuse(&self) {
        match &self.ownership {
            #[cfg(test)]
            GgmlBackendBufferOwnership::Direct(_) => {}
            GgmlBackendBufferOwnership::Admitted(allocation) => allocation.record_receipt_reuse(),
        }
    }

    pub(super) fn raw(&self) -> NonNull<c_void> {
        match &self.ownership {
            #[cfg(test)]
            GgmlBackendBufferOwnership::Direct(owner) => owner.raw,
            GgmlBackendBufferOwnership::Admitted(allocation) => allocation.owner().raw,
        }
    }

    fn allocate_context_buffer(
        context: NonNull<c_void>,
        backend: NonNull<c_void>,
        usage: c_int,
        semantics: NativeMemoryClaimSemantics,
    ) -> Result<Self, GgmlCpuGraphError> {
        ensure_backend_device_present(backend)?;
        let native_allocate = || {
            let raw =
                unsafe { ffi::ggml_backend_alloc_ctx_tensors(context.as_ptr(), backend.as_ptr()) };
            let raw = NonNull::new(raw)
                .ok_or_else(|| backend_buffer_allocation_failure(backend_name(backend)))?;
            unsafe { ffi::ggml_backend_buffer_set_usage(raw.as_ptr(), usage) };
            Ok(GgmlRawBackendBufferGuard {
                raw,
                released: false,
            })
        };

        let buft =
            NonNull::new(unsafe { ffi::ggml_backend_get_default_buffer_type(backend.as_ptr()) })
                .ok_or_else(|| GgmlCpuGraphError::MemoryAdmission {
                    operation: "context-buffer/describe",
                    reason: "backend returned no default buffer type".to_owned(),
                })?;
        let usage = u32::try_from(usage).map_err(|_| GgmlCpuGraphError::MemoryAdmission {
            operation: "context-buffer/describe",
            reason: format!("negative or out-of-range buffer usage {usage}"),
        })?;
        let chunks = measure_context_buffer_chunks(context, buft)?;
        let mut request_semantics = BTreeMap::new();
        let mut requests = Vec::with_capacity(chunks.len());
        for (index, chunk) in chunks.into_iter().enumerate() {
            let request_id =
                u64::try_from(index + 1).map_err(|_| GgmlCpuGraphError::MemoryAdmission {
                    operation: "context-buffer/describe",
                    reason: "context buffer chunk count exceeds u64".to_owned(),
                })?;
            requests.push(ffi::GgmlBackendMemoryRequestV1 {
                kind: ffi::GGML_BACKEND_MEMORY_REQUEST_BUFFER,
                usage,
                request_id,
                backend: backend.as_ptr(),
                buft: buft.as_ptr(),
                requested_bytes: u64::try_from(chunk.requested_bytes).map_err(|_| {
                    GgmlCpuGraphError::MemoryAdmission {
                        operation: "context-buffer/describe",
                        reason: "requested buffer chunk bytes exceed u64".to_owned(),
                    }
                })?,
                max_tensor_bytes: u64::try_from(chunk.max_tensor_bytes).map_err(|_| {
                    GgmlCpuGraphError::MemoryAdmission {
                        operation: "context-buffer/describe",
                        reason: "maximum tensor bytes exceed u64".to_owned(),
                    }
                })?,
                ..Default::default()
            });
            request_semantics.insert(
                request_id,
                NativeMemoryClaimSemantics {
                    resource_id: format!("{}-chunk-{index}", semantics.resource_id),
                    ..semantics.clone()
                },
            );
        }
        allocate_native_buffers_with_admission(
            "context-buffer",
            backend,
            requests,
            request_semantics,
            semantics,
            true,
            native_allocate,
        )
    }
}

pub(super) fn allocate_native_buffer_with_admission(
    operation: &'static str,
    backend: NonNull<c_void>,
    request: ffi::GgmlBackendMemoryRequestV1,
    semantics: NativeMemoryClaimSemantics,
    record_capacity: bool,
    native_allocate: impl FnOnce() -> Result<GgmlRawBackendBufferGuard, GgmlCpuGraphError>,
) -> Result<GgmlBackendBufferGuard, GgmlCpuGraphError> {
    let request_id = request.request_id;
    allocate_native_buffers_with_admission(
        operation,
        backend,
        vec![request],
        BTreeMap::from([(request_id, semantics.clone())]),
        semantics,
        record_capacity,
        native_allocate,
    )
}

fn allocate_native_buffers_with_admission(
    operation: &'static str,
    backend: NonNull<c_void>,
    requests: Vec<ffi::GgmlBackendMemoryRequestV1>,
    request_semantics: BTreeMap<u64, NativeMemoryClaimSemantics>,
    shared_semantics: NativeMemoryClaimSemantics,
    record_capacity: bool,
    native_allocate: impl FnOnce() -> Result<GgmlRawBackendBufferGuard, GgmlCpuGraphError>,
) -> Result<GgmlBackendBufferGuard, GgmlCpuGraphError> {
    let Some(broker) =
        crate::models::native_execution_services::current_native_execution_memory_broker()
    else {
        #[cfg(test)]
        {
            return native_allocate().map(|owner| GgmlBackendBufferGuard {
                ownership: GgmlBackendBufferOwnership::Direct(owner),
            });
        }
        #[cfg(not(test))]
        {
            return Err(memory_admission_failure_maybe(
                operation,
                "process-wide native execution memory broker is not installed",
                record_capacity,
            ));
        }
    };
    let abi = unsafe { BackendMemoryAbi::from_backend(backend.as_ptr()) }.map_err(|source| {
        memory_admission_error_maybe(operation, source.into(), record_capacity)
    })?;
    let group = NativeQuotedBackendGroup::quote(
        operation,
        backend_memory_identity(backend)?,
        abi,
        requests,
        request_semantics,
        shared_semantics,
    )
    .map_err(|source| memory_admission_error_maybe(operation, source, record_capacity))?;
    let transaction = NativeMemoryAdmissionPlan::from_groups(vec![group])
        .and_then(|plan| {
            plan.try_reserve(
                &broker,
                crate::models::native_execution_services::current_memory_reservation_cohort_id(),
            )
        })
        .map_err(|source| memory_admission_error_maybe(operation, source, record_capacity))?;
    let allocation = transaction
        .commit_engine_owned_with(|| {
            native_allocate().map_err(|source| {
                NativeEngineCommitFailure::new(source, ffi::GGML_STATUS_ALLOC_FAILED, true)
            })
        })
        .map_err(|error| match error {
            NativeMemoryAllocationError::NativeCommit { source, .. } => source,
            NativeMemoryAllocationError::PostAllocationStats { source, .. } => {
                memory_admission_error_maybe(operation, source, record_capacity)
            }
            other => memory_admission_failure_maybe(operation, other.to_string(), record_capacity),
        })?;
    Ok(GgmlBackendBufferGuard {
        ownership: GgmlBackendBufferOwnership::Admitted(allocation),
    })
}
