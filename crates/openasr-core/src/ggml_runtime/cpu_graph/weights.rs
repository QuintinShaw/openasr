#[cfg(test)]
use super::Cell;
use super::backend::{backend_name, cstr_lossy};
#[cfg(test)]
use super::execute::map_compute_status;

#[cfg(test)]
use super::execute::TEST_FORCE_COPIED_WEIGHT_BINDING;
use super::memory::{
    GgmlBackendBufferGuard, GgmlContextGuard, GgmlRawBackendBufferGuard, GgufContextGuard,
    allocate_native_buffer_with_admission,
};
#[cfg(test)]
use super::outputs::read_tensor_bytes;
use super::tensor::{checked_dim_to_i64, ggml_type_name_lossy, write_tensor_data};
use super::{
    AllocationLifetime, Arc, DeviceMemorySnapshot, ExecutionPlacement, F16_WIDTH_BYTES,
    F32_WIDTH_BYTES, GgmlCpuGraphBackend, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlCpuTensor,
    GgmlRuntimeSource, GgufTensorDataReader, GgufWeightTensorPayload, HashMap, I32_WIDTH_BYTES,
    MemoryDomainKey, MemoryObservationConfidence, Mmap, NativeMemoryClaimSemantics, NonNull,
    PackWeightResidencyHandle, Path, PhantomData, PhaseSet, Rc, RefCell, Weak, c_int, c_void, ffi,
    ptr,
};

pub(crate) struct GgmlStaticTensorArena {
    context: GgmlContextGuard,
    backend: NonNull<c_void>,
    buffer: Option<GgmlBackendBufferGuard>,
    require_direct_matmul_weight_support: bool,
    usage: GgmlStaticTensorArenaUsage,
}

/// Typed purpose for a persistent tensor arena. This prevents mutable model
/// state from being mislabeled as immutable weights at the backend boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GgmlStaticTensorArenaUsage {
    Weights,
    State,
}

impl GgmlStaticTensorArenaUsage {
    pub(super) const fn backend_buffer_usage(self) -> c_int {
        match self {
            Self::Weights => ffi::GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
            Self::State => ffi::GGML_BACKEND_BUFFER_USAGE_COMPUTE,
        }
    }
}

#[allow(dead_code)]
pub(super) enum GgmlWeightMaterialization {
    HostImported {
        source_identity: crate::ggml_runtime::StrongFileIdentity,
        _buffer: GgmlBackendBufferGuard,
        _mmap: std::sync::Arc<Mmap>,
        _pack_weight_residency: Option<PackWeightResidencyHandle>,
    },
    DeviceCopied {
        lane: crate::models::native_execution_services::ExecutionLaneKey,
        _buffer: GgmlBackendBufferGuard,
    },
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum GgmlWeightMaterializationKind {
    HostImported,
    DeviceCopied,
}

#[allow(dead_code)]
impl GgmlWeightMaterialization {
    fn kind(&self) -> GgmlWeightMaterializationKind {
        match self {
            Self::HostImported { .. } => GgmlWeightMaterializationKind::HostImported,
            Self::DeviceCopied { .. } => GgmlWeightMaterializationKind::DeviceCopied,
        }
    }

    pub(super) fn host_import_capability_for_kind(
        kind: GgmlWeightMaterializationKind,
        source_identity: Option<crate::ggml_runtime::StrongFileIdentity>,
    ) -> Option<ResidentHostImportCapability> {
        match (kind, source_identity) {
            (GgmlWeightMaterializationKind::HostImported, Some(source_identity)) => {
                Some(ResidentHostImportCapability { source_identity })
            }
            (GgmlWeightMaterializationKind::HostImported, None)
            | (GgmlWeightMaterializationKind::DeviceCopied, _) => None,
        }
    }

    fn host_import_capability(&self) -> Option<ResidentHostImportCapability> {
        match self {
            Self::HostImported {
                source_identity, ..
            } => Self::host_import_capability_for_kind(self.kind(), Some(*source_identity)),
            Self::DeviceCopied { .. } => Self::host_import_capability_for_kind(self.kind(), None),
        }
    }

    fn buffer(&self) -> &GgmlBackendBufferGuard {
        match self {
            Self::HostImported { _buffer, .. } | Self::DeviceCopied { _buffer, .. } => _buffer,
        }
    }

    fn mmap(&self) -> Option<&std::sync::Arc<Mmap>> {
        match self {
            Self::HostImported { _mmap, .. } => Some(_mmap),
            Self::DeviceCopied { .. } => None,
        }
    }
}

pub(super) struct GgmlLoadedWeightContextInner {
    #[allow(dead_code)]
    pub(super) materialization: GgmlWeightMaterialization,
    pub(super) _context: GgmlContextGuard,
    tensors: HashMap<String, GgmlLoadedTensor>,
}

/// Cloneable owner for one pack-wide native weight binding. A GGUF load binds
/// every tensor in the pack into one backend buffer, even when the caller only
/// consumes one model stage. Multi-stage families therefore share the inner
/// binding while any of their runtimes remain alive instead of registering the
/// whole pack once per encoder/projector/decoder runner.
#[derive(Clone)]
pub(crate) struct GgmlLoadedWeightContext {
    pub(super) inner: Rc<GgmlLoadedWeightContextInner>,
}

/// Opaque proof that the real GGML loaded-weight import completed for one
/// exact source generation. Only this module can construct it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResidentHostImportCapability {
    source_identity: crate::ggml_runtime::StrongFileIdentity,
}

/// Opaque proof that a real GGML device-copy allocation has been selected on
/// one concrete execution lane. Only the backend seam can construct it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ResidentDeviceCopyCapability {
    lane: crate::models::native_execution_services::ExecutionLaneKey,
}

impl GgmlLoadedWeightContext {
    #[allow(dead_code)]
    pub(crate) fn resident_host_import_capability(&self) -> Option<ResidentHostImportCapability> {
        self.inner.materialization.host_import_capability()
    }

    #[allow(dead_code)]
    pub(crate) fn resident_device_copy_capability(&self) -> Option<ResidentDeviceCopyCapability> {
        match &self.inner.materialization {
            GgmlWeightMaterialization::HostImported { .. } => None,
            GgmlWeightMaterialization::DeviceCopied { lane, .. } => {
                Some(ResidentDeviceCopyCapability { lane: lane.clone() })
            }
        }
    }
}

impl ResidentHostImportCapability {
    pub(crate) fn proves_preflight(
        self,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
    ) -> bool {
        self.source_identity == preflight.runtime_source().strong_file_identity()
    }

    #[cfg(test)]
    pub(crate) fn for_test(source_identity: crate::ggml_runtime::StrongFileIdentity) -> Self {
        Self { source_identity }
    }
}

impl ResidentDeviceCopyCapability {
    pub(crate) fn lane(&self) -> &crate::models::native_execution_services::ExecutionLaneKey {
        &self.lane
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        lane: crate::models::native_execution_services::ExecutionLaneKey,
    ) -> Self {
        Self { lane }
    }
}

/// Opaque diagnostic identity for one pack-wide native weight binding.
/// Keeping this typed prevents family code from sharing or dereferencing raw
/// backend pointers while still allowing it to prove that co-located stages
/// resolved the same backend and the same cached `Rc` owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GgmlLoadedWeightBindingIdentity {
    backend_address: usize,
    context_address: usize,
}

/// NES-scoped coalescing key for one pack-wide loaded-weight owner.
///
/// Content identity is always required. Lane is always present so CPU and
/// accelerator (or distinct cards/placements) never share. Host-import versus
/// copied-buffer is part of the key: a failed host-import that materializes a
/// copy is a second physical owner and must not hit the host-import slot.
/// Host-import also keys the open mapping Arc so two separately admitted files
/// cannot alias one mmap. Device-copied GPU buffers do not: they live on the
/// device, and a later candidate attempt that re-admits the same content must
/// reuse that copy instead of quoting a second pack-sized VRAM envelope.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LoadedWeightOwnerKey {
    content_id: String,
    source_identity: crate::ggml_runtime::StrongFileIdentity,
    mapping_identity: usize,
    kind: GgmlWeightMaterializationKind,
    lane: crate::models::native_execution_services::ExecutionLaneKey,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LoadedWeightOwnerSlot {
    scope: crate::models::native_execution_services::NativeExecutionScopeId,
    key: LoadedWeightOwnerKey,
}

/// Handle to the NES-owned loaded-weight owner table. ggml contexts are
/// thread-affine and `!Send`, so they cannot enter
/// [`crate::models::admitted_host_object_cache::AdmittedHostObjectCache`] or a
/// second pinned actor (family graph construction still consumes raw tensor
/// pointers on the construction thread). This handle is the canonical
/// publication API: production loaders never write a process-global TLS owner
/// map. The thread-local slot table below is only the `!Send` payload storage
/// for one NES identity on the current owner thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LoadedWeightOwnerCache {
    scope: crate::models::native_execution_services::NativeExecutionScopeId,
}

thread_local! {
    /// Weak payload storage behind the NES-scoped [`LoadedWeightOwnerCache`]
    /// interface. This is not an owner/publication authority: keys include the
    /// service scope, values cannot extend native lifetime, and all access is
    /// mediated by the cache handle carried in `NativeExecutionContext`.
    static LOADED_WEIGHT_OWNER_SLOTS: RefCell<
        HashMap<LoadedWeightOwnerSlot, Weak<GgmlLoadedWeightContextInner>>,
    > = RefCell::new(HashMap::new());
}

impl LoadedWeightOwnerCache {
    pub(crate) fn new(
        scope: crate::models::native_execution_services::NativeExecutionScopeId,
    ) -> Self {
        Self { scope }
    }

    fn key(
        source: &GgmlRuntimeSource,
        kind: GgmlWeightMaterializationKind,
        backend_kind: GgmlCpuGraphBackend,
    ) -> LoadedWeightOwnerKey {
        let lane =
            crate::models::native_execution_services::current_execution_lane_key(backend_kind);
        // Pack-wide weight buffers live on the device, not in a placement. A
        // Vulkan Hybrid request still DeviceCopies the same GGUF onto Vulkan0
        // for the encoder (FullDevice stage) and GPU decoder; hashing Hybrid
        // vs FullDevice as distinct owners doubles the 32 MiB copy.
        let lane = if matches!(backend_kind, GgmlCpuGraphBackend::Cpu) {
            lane
        } else {
            lane.for_stage(backend_kind, ExecutionPlacement::FullDevice)
        };
        LoadedWeightOwnerKey {
            content_id: source.content_id().to_string(),
            source_identity: source.strong_file_identity(),
            mapping_identity: match kind {
                GgmlWeightMaterializationKind::HostImported => source.backing_mmap_identity(),
                GgmlWeightMaterializationKind::DeviceCopied => 0,
            },
            kind,
            lane,
        }
    }

    fn lookup(&self, key: &LoadedWeightOwnerKey) -> Option<Rc<GgmlLoadedWeightContextInner>> {
        LOADED_WEIGHT_OWNER_SLOTS.with(|slots| {
            let mut slots = slots.borrow_mut();
            slots.retain(|_, weak| weak.strong_count() > 0);
            slots
                .get(&LoadedWeightOwnerSlot {
                    scope: self.scope,
                    key: key.clone(),
                })
                .and_then(std::rc::Weak::upgrade)
        })
    }

    fn publish(&self, key: LoadedWeightOwnerKey, inner: &Rc<GgmlLoadedWeightContextInner>) {
        LOADED_WEIGHT_OWNER_SLOTS.with(|slots| {
            let mut slots = slots.borrow_mut();
            slots.retain(|_, weak| weak.strong_count() > 0);
            slots.insert(
                LoadedWeightOwnerSlot {
                    scope: self.scope,
                    key,
                },
                Rc::downgrade(inner),
            );
        });
    }

    pub(crate) fn clear(&self) {
        LOADED_WEIGHT_OWNER_SLOTS.with(|slots| {
            slots
                .borrow_mut()
                .retain(|slot, _| slot.scope != self.scope);
        });
    }

    pub(crate) fn evict_content_id(&self, pack_content_id: &str) {
        LOADED_WEIGHT_OWNER_SLOTS.with(|slots| {
            slots.borrow_mut().retain(|slot, _| {
                slot.scope != self.scope || slot.key.content_id != pack_content_id
            });
        });
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GgmlStaticTensor {
    raw: NonNull<c_void>,
}

impl GgmlStaticTensor {
    pub(crate) fn as_graph_tensor<'a>(self) -> GgmlCpuTensor<'a> {
        GgmlCpuTensor {
            raw: self.raw,
            owner_context: None,
            _marker: PhantomData,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GgmlLoadedTensor {
    pub(super) raw: NonNull<c_void>,
}

impl GgmlLoadedTensor {
    pub(crate) fn as_graph_tensor<'a>(self) -> GgmlCpuTensor<'a> {
        GgmlCpuTensor {
            raw: self.raw,
            owner_context: None,
            _marker: PhantomData,
        }
    }
}

impl GgmlCpuGraphRunner {
    pub(crate) fn loaded_weight_binding_identity(
        &self,
        loaded: &GgmlLoadedWeightContext,
    ) -> GgmlLoadedWeightBindingIdentity {
        GgmlLoadedWeightBindingIdentity {
            backend_address: self.backend.raw.as_ptr() as usize,
            context_address: Rc::as_ptr(&loaded.inner) as usize,
        }
    }

    /// Loads GGUF weights from `source`'s own already-open mapping -- never a
    /// fresh `File::open` of `source.path()`. This is what keeps the runtime
    /// cache key (built from `source.content_id()`, see
    /// `models::runtime_cache_coordinator::PackContentKey`) and the weight
    /// bytes actually bound into the graph provably from the same open
    /// handle: a caller that already validated/opened a `GgmlRuntimeSource`
    /// for this request must pass that same source here instead of
    /// re-deriving one from a path.
    #[cfg(test)]
    pub(crate) fn load_gguf_weight_context(
        &self,
        source: &GgmlRuntimeSource,
    ) -> Result<GgmlLoadedWeightContext, GgmlCpuGraphError> {
        self.load_gguf_weight_context_with_reader(source, || {
            GgufTensorDataReader::from_runtime_source(source).map_err(|error| {
                GgmlCpuGraphError::LoadedWeightContextFailed {
                    reason: error.to_string(),
                }
            })
        })
    }

    pub(crate) fn load_gguf_weight_context_from_preflight(
        &self,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
    ) -> Result<GgmlLoadedWeightContext, GgmlCpuGraphError> {
        self.load_gguf_weight_context_with_reader(&preflight.runtime_source, || {
            crate::ggml_runtime::build_runtime_tensor_reader_from_preflight(preflight).map_err(
                |error| GgmlCpuGraphError::LoadedWeightContextFailed {
                    reason: error.to_string(),
                },
            )
        })
    }

    /// Transient stage weights must neither consume nor publish whole-pack
    /// cache entries. Keep the full preflight and its held mapping intact.
    pub(crate) fn load_transient_weight_subset(
        &self,
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        prefix: &str,
    ) -> Result<GgmlLoadedWeightContext, GgmlCpuGraphError> {
        let reader = crate::ggml_runtime::build_runtime_tensor_reader_from_preflight(preflight)
            .map_err(|error| GgmlCpuGraphError::LoadedWeightContextFailed {
                reason: error.to_string(),
            })?;
        GgmlLoadedWeightContext::from_runtime_source_with_backend_and_reader(
            &preflight.runtime_source,
            &reader,
            self.backend.raw,
            self.backend_kind,
            self.backend_kind.is_gpu_class() && self.scheduler.is_none(),
            Some(prefix),
        )
    }

    fn load_gguf_weight_context_with_reader(
        &self,
        source: &GgmlRuntimeSource,
        build_reader: impl FnOnce() -> Result<GgufTensorDataReader, GgmlCpuGraphError>,
    ) -> Result<GgmlLoadedWeightContext, GgmlCpuGraphError> {
        let require_direct_backend_matmul_support =
            self.backend_kind.is_gpu_class() && self.scheduler.is_none();
        let preferred_kind = if backend_supports_host_import_weight_buffer(self.backend.raw) {
            GgmlWeightMaterializationKind::HostImported
        } else {
            GgmlWeightMaterializationKind::DeviceCopied
        };
        let owners = crate::models::native_execution_services::current_loaded_weight_owners();
        if let Some(owners) = owners.as_ref() {
            let key = LoadedWeightOwnerCache::key(source, preferred_kind, self.backend_kind);
            if let Some(inner) = owners.lookup(&key) {
                if require_direct_backend_matmul_support {
                    validate_direct_backend_matmul_weight_support(
                        inner._context.raw,
                        self.backend.raw,
                        source.path(),
                    )?;
                }
                let loaded = GgmlLoadedWeightContext { inner };
                loaded.record_receipt_reuse();
                return Ok(loaded);
            }
        }

        let reader = build_reader()?;
        let loaded = GgmlLoadedWeightContext::from_runtime_source_with_backend_and_reader(
            source,
            &reader,
            self.backend.raw,
            self.backend_kind,
            require_direct_backend_matmul_support,
            None,
        )?;
        if let Some(owners) = owners {
            let key = LoadedWeightOwnerCache::key(
                source,
                loaded.inner.materialization.kind(),
                self.backend_kind,
            );
            owners.publish(key, &loaded.inner);
        }
        Ok(loaded)
    }
}

impl GgmlLoadedWeightContext {
    pub(crate) fn tensor(&self, name: &str) -> Option<GgmlLoadedTensor> {
        self.inner.tensors.get(name).copied()
    }

    /// Return only a native f32 vector, never a flattened matrix or a weight
    /// that would require the caller's host conversion.
    pub(crate) fn f32_vector(&self, name: &str, len: usize) -> Option<GgmlLoadedTensor> {
        self.tensor_with_layout(name, ffi::GGML_TYPE_F32, &[len as u64])
    }

    pub(crate) fn tensor_with_layout(
        &self,
        name: &str,
        storage: i32,
        dims: &[u64],
    ) -> Option<GgmlLoadedTensor> {
        if dims.is_empty() || dims.len() > ffi::GGML_MAX_DIMS || dims.contains(&0) {
            return None;
        }
        let tensor = self.tensor(name)?;
        let mut expected = [1; ffi::GGML_MAX_DIMS];
        for (dst, &dim) in expected.iter_mut().zip(dims) {
            *dst = i64::try_from(dim).ok()?;
        }
        // SAFETY: the borrowed context owns the immutable GGUF tensor metadata
        // for this lookup, including the layout prefix used by graph builders.
        let layout = unsafe { &*tensor.raw.as_ptr().cast::<ffi::GgmlTensorLayoutPrefix>() };
        (layout.type_ == storage && layout.ne == expected).then_some(tensor)
    }

    pub(crate) fn record_receipt_reuse(&self) {
        match &self.inner.materialization {
            GgmlWeightMaterialization::HostImported {
                _buffer,
                _pack_weight_residency,
                ..
            } => {
                _buffer.record_receipt_reuse();
                if let Some(residency) = _pack_weight_residency.as_ref() {
                    residency.record_receipt_reuse();
                }
            }
            GgmlWeightMaterialization::DeviceCopied { _buffer, .. } => {
                _buffer.record_receipt_reuse();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn shares_storage_with(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }

    /// Builds the metadata skeleton and weight reader from the exact same held
    /// mapping. Reopening `source.path()` for the skeleton would allow an
    /// atomic path replacement to pair one generation's shapes with another
    /// generation's bytes, which can reach backend assertions before Rust has
    /// a chance to fail closed.
    fn from_runtime_source_with_backend_and_reader(
        source: &GgmlRuntimeSource,
        reader: &GgufTensorDataReader,
        backend: NonNull<c_void>,
        backend_kind: GgmlCpuGraphBackend,
        require_direct_backend_matmul_support: bool,
        prefix: Option<&str>,
    ) -> Result<Self, GgmlCpuGraphError> {
        let path = source.path();
        let mmap = source.backing_mmap();
        let context_bytes = reader
            .tensor_index()
            .tensors()
            .len()
            .checked_mul(unsafe { ffi::ggml_tensor_overhead() })
            .ok_or_else(|| GgmlCpuGraphError::MemoryAdmission {
                operation: "ggml-loaded-weight-context",
                reason: "loaded weight tensor metadata size overflowed".to_string(),
            })?;
        let context_memory =
            GgmlContextGuard::reserve_system_memory(context_bytes, "ggml.loaded-weight-context")?;
        let mut ggml_ctx_raw: ffi::GgmlContextRaw = ptr::null_mut();
        let mut parse_error = ffi::GGUF_PARSE_ERROR_NONE;
        let gguf_ctx_raw = unsafe {
            ffi::gguf_init_from_buffer_with_limits(
                mmap.as_ptr().cast(),
                mmap.len(),
                ffi::GgufInitParams {
                    no_alloc: true,
                    ctx: &mut ggml_ctx_raw,
                },
                crate::ggml_runtime::runtime_gguf_parse_limits(),
                &mut parse_error,
            )
        };
        let Some(gguf_ctx_raw) = NonNull::new(gguf_ctx_raw) else {
            return Err(GgmlCpuGraphError::LoadedWeightContextFailed {
                reason: format!(
                    "bounded gguf skeleton parse failed for {} (error={parse_error})",
                    path.display()
                ),
            });
        };
        let gguf_ctx = GgufContextGuard { raw: gguf_ctx_raw };
        let Some(ggml_ctx_raw) = NonNull::new(ggml_ctx_raw) else {
            return Err(GgmlCpuGraphError::LoadedWeightContextFailed {
                reason: format!(
                    "gguf_init_from_buffer did not return ggml context for {}",
                    path.display()
                ),
            });
        };
        let context = GgmlContextGuard::from_raw(ggml_ctx_raw, context_memory);
        // The backend allocator walks every tensor in its context. Filtering
        // the subsequent upload loop alone would still reserve the full pack.
        let context = match prefix {
            Some(prefix) => gguf_ctx.selected_weight_metadata(prefix, context_bytes)?,
            None => context,
        };
        if require_direct_backend_matmul_support {
            validate_direct_backend_matmul_weight_support(context.raw, backend, path)?;
        }
        let materialization = match maybe_allocate_weight_buffer_from_host_ptr(backend, reader)? {
            Some((buffer, mmap, residency)) => GgmlWeightMaterialization::HostImported {
                source_identity: source.strong_file_identity(),
                _buffer: buffer,
                _mmap: mmap,
                _pack_weight_residency: residency,
            },
            None => GgmlWeightMaterialization::DeviceCopied {
                lane: crate::models::native_execution_services::current_execution_lane_key(
                    backend_kind,
                ),
                _buffer: GgmlBackendBufferGuard::allocate_weights(context.raw, backend)?,
            },
        };
        let mut tensors = HashMap::new();
        let mut tensor_raw = unsafe { ffi::ggml_get_first_tensor(context.raw.as_ptr()) };
        while let Some(raw) = NonNull::new(tensor_raw) {
            let name = unsafe { cstr_lossy(ffi::ggml_get_name(raw.as_ptr())) };
            let payload = reader.host_tensor_bytes_by_name(&name).map_err(|error| {
                GgmlCpuGraphError::LoadedWeightContextFailed {
                    reason: format!(
                        "could not read tensor '{name}' from {}: {error}",
                        path.display()
                    ),
                }
            })?;
            if let Some(mmap) = materialization.mmap() {
                let addr = unsafe { mmap.as_ptr().add(payload.start).cast_mut().cast::<c_void>() };
                let status = unsafe {
                    ffi::ggml_backend_tensor_alloc(
                        materialization.buffer().raw().as_ptr(),
                        raw.as_ptr(),
                        addr,
                    )
                };
                if status != ffi::GGML_STATUS_SUCCESS {
                    return Err(GgmlCpuGraphError::LoadedWeightContextFailed {
                        reason: format!(
                            "backend tensor alloc failed for '{name}' with status={status}"
                        ),
                    });
                }
            } else {
                let status = unsafe {
                    ffi::ggml_backend_tensor_set(
                        raw.as_ptr(),
                        payload.bytes.as_ptr().cast::<c_void>(),
                        0,
                        payload.bytes.len(),
                    )
                };
                if status != ffi::GGML_STATUS_SUCCESS {
                    return Err(GgmlCpuGraphError::LoadedWeightContextFailed {
                        reason: format!(
                            "backend tensor upload failed for '{name}' with status={status}"
                        ),
                    });
                }
            }
            tensors.insert(name, GgmlLoadedTensor { raw });
            tensor_raw = unsafe { ffi::ggml_get_next_tensor(context.raw.as_ptr(), raw.as_ptr()) };
        }
        drop(gguf_ctx);
        crate::stage_timing::log_detail_event(
            "ggml_runtime",
            format_args!(
                "stage=weight_binding kind={:?} pack_bytes={}",
                materialization.kind(),
                source.byte_len()
            ),
        );
        Ok(Self {
            inner: Rc::new(GgmlLoadedWeightContextInner {
                materialization,
                _context: context,
                tensors,
            }),
        })
    }
}

impl GgmlStaticTensorArena {
    pub(super) fn new(
        context_bytes: usize,
        backend: NonNull<c_void>,
        require_direct_matmul_weight_support: bool,
        usage: GgmlStaticTensorArenaUsage,
    ) -> Result<Self, GgmlCpuGraphError> {
        if context_bytes == 0 {
            return Err(GgmlCpuGraphError::InvalidContextBytes);
        }
        Ok(Self {
            context: GgmlContextGuard::new(context_bytes, "ggml.static-tensor-arena-context")?,
            backend,
            buffer: None,
            require_direct_matmul_weight_support,
            usage,
        })
    }

    #[cfg(test)]
    pub(crate) fn backend_buffer_capacity_bytes(&self) -> Option<u64> {
        self.buffer.as_ref().and_then(|buffer| {
            u64::try_from(unsafe { ffi::ggml_backend_buffer_get_size(buffer.raw().as_ptr()) }).ok()
        })
    }

    pub(crate) fn new_tensor_2d_f16(
        &self,
        ne0: usize,
        ne1: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.new_tensor_2d_typed(ne0, ne1, ffi::GGML_TYPE_F16, tensor_name)
    }

    pub(crate) fn new_tensor_2d_typed(
        &self,
        ne0: usize,
        ne1: usize,
        ggml_type: i32,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_new_tensor_2d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_2d(self.context.raw.as_ptr(), ggml_type, ne0_i64, ne1_i64)
        };
        NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
            GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            },
        )
    }

    pub(crate) fn new_matmul_weight_2d_typed(
        &self,
        ne0: usize,
        ne1: usize,
        ggml_type: i32,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        if self.require_direct_matmul_weight_support {
            validate_direct_matmul_weight_type(self.backend, ggml_type, tensor_name)?;
        }
        self.new_tensor_2d_typed(ne0, ne1, ggml_type, tensor_name)
    }

    pub(crate) fn new_tensor_1d_f32(
        &self,
        len: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_new_tensor_1d")?;
        let len_i64 = checked_dim_to_i64(len)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_1d(self.context.raw.as_ptr(), ffi::GGML_TYPE_F32, len_i64)
        };
        NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
            GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            },
        )
    }

    pub(crate) fn new_tensor_1d_i32(
        &self,
        len: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_new_tensor_1d")?;
        let len_i64 = checked_dim_to_i64(len)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_1d(self.context.raw.as_ptr(), ffi::GGML_TYPE_I32, len_i64)
        };
        NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
            GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            },
        )
    }

    pub(crate) fn new_tensor_2d_f32(
        &self,
        ne0: usize,
        ne1: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.new_tensor_2d_typed(ne0, ne1, ffi::GGML_TYPE_F32, tensor_name)
    }

    #[allow(dead_code)]
    pub(crate) fn new_tensor_3d_f32(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.new_tensor_3d_typed(ne0, ne1, ne2, ffi::GGML_TYPE_F32, tensor_name)
    }

    #[allow(dead_code)]
    pub(crate) fn new_tensor_3d_f16(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.new_tensor_3d_typed(ne0, ne1, ne2, ffi::GGML_TYPE_F16, tensor_name)
    }

    #[allow(dead_code)]
    pub(crate) fn new_tensor_3d_typed(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ggml_type: i32,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_new_tensor_3d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_3d(
                self.context.raw.as_ptr(),
                ggml_type,
                ne0_i64,
                ne1_i64,
                ne2_i64,
            )
        };
        NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
            GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            },
        )
    }

    #[allow(dead_code)]
    pub(crate) fn new_tensor_from_weight_payload(
        &self,
        payload: &GgufWeightTensorPayload<'_>,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_new_tensor_from_weight_payload")?;
        match payload.dims.as_slice() {
            [ne0] => {
                let ne0 = checked_dim_to_i64(*ne0)?;
                let raw = unsafe {
                    ffi::ggml_new_tensor_1d(
                        self.context.raw.as_ptr(),
                        payload.element_type.ggml_type(),
                        ne0,
                    )
                };
                NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
                    GgmlCpuGraphError::TensorAllocationFailed {
                        tensor: "weight_payload",
                    },
                )
            }
            [ne0, ne1] => self.new_tensor_2d_typed(
                *ne0,
                *ne1,
                payload.element_type.ggml_type(),
                "weight_payload",
            ),
            [ne0, ne1, ne2] => {
                let ne0 = checked_dim_to_i64(*ne0)?;
                let ne1 = checked_dim_to_i64(*ne1)?;
                let ne2 = checked_dim_to_i64(*ne2)?;
                let raw = unsafe {
                    ffi::ggml_new_tensor_3d(
                        self.context.raw.as_ptr(),
                        payload.element_type.ggml_type(),
                        ne0,
                        ne1,
                        ne2,
                    )
                };
                NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
                    GgmlCpuGraphError::TensorAllocationFailed {
                        tensor: "weight_payload",
                    },
                )
            }
            _ => Err(GgmlCpuGraphError::UnsupportedWeightTensorRank {
                tensor: payload.metadata.name.clone(),
                rank: payload.dims.len(),
            }),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn new_tensor_4d_f32(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.new_tensor_4d_typed(ne0, ne1, ne2, ne3, ffi::GGML_TYPE_F32, tensor_name)
    }

    #[allow(dead_code)]
    pub(crate) fn new_tensor_4d_f16(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.new_tensor_4d_typed(ne0, ne1, ne2, ne3, ffi::GGML_TYPE_F16, tensor_name)
    }

    #[allow(dead_code)]
    pub(crate) fn new_tensor_4d_typed(
        &self,
        ne0: usize,
        ne1: usize,
        ne2: usize,
        ne3: usize,
        ggml_type: i32,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_new_tensor_4d")?;
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let ne2_i64 = checked_dim_to_i64(ne2)?;
        let ne3_i64 = checked_dim_to_i64(ne3)?;
        let raw = unsafe {
            ffi::ggml_new_tensor_4d(
                self.context.raw.as_ptr(),
                ggml_type,
                ne0_i64,
                ne1_i64,
                ne2_i64,
                ne3_i64,
            )
        };
        NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
            GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            },
        )
    }

    pub(crate) fn graph_tensor<'a>(&self, tensor: GgmlStaticTensor) -> GgmlCpuTensor<'a> {
        GgmlCpuTensor {
            raw: tensor.raw,
            owner_context: None,
            _marker: PhantomData,
        }
    }

    /// Reinterprets one already-bound pack weight in this arena's metadata
    /// context without allocating or copying its payload. Some GGUF families
    /// describe a logical `[rows, columns]` matrix with that dimension order,
    /// while ggml matmul consumes the same contiguous bytes as
    /// `[columns, rows]`. The returned descriptor is only an external view;
    /// its `GgmlLoadedWeightContext` owner must outlive this arena and every
    /// graph that references the view.
    pub(crate) fn reshape_loaded_tensor_2d(
        &self,
        input: GgmlLoadedTensor,
        ne0: usize,
        ne1: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.reshape_loaded_tensor(input, &[ne0, ne1], tensor_name)
    }

    pub(crate) fn reshape_loaded_tensor(
        &self,
        input: GgmlLoadedTensor,
        dims: &[usize],
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_reshape_2d(loaded)")?;
        if dims.is_empty() || dims.len() > ffi::GGML_MAX_DIMS {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "loaded tensor reshape supports rank 1 through 4",
            });
        }
        let layout = unsafe { *(input.raw.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
        if layout.buffer.is_null() || layout.data.is_null() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "loaded tensor must have a live backend binding before reshape",
            });
        }
        if !unsafe { ffi::ggml_is_contiguous(input.raw.as_ptr()) } {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "loaded tensor reshape requires contiguous storage",
            });
        }
        let expected = dims.iter().try_fold(1_usize, |total, dim| {
            total
                .checked_mul(*dim)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "loaded tensor reshape target overflows usize",
                })
        })?;
        let actual =
            usize::try_from(unsafe { ffi::ggml_nelements(input.raw.as_ptr()) }).map_err(|_| {
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "loaded tensor element count exceeds usize boundary",
                }
            })?;
        if actual != expected {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "loaded tensor reshape target must preserve element count",
            });
        }
        let block_size =
            usize::try_from(ffi::ggml_blck_size_checked(layout.type_).map_err(|error| {
                GgmlCpuGraphError::InvalidGgmlType {
                    ggml_type: error.raw,
                    tensor: tensor_name.to_string(),
                }
            })?)
            .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "loaded tensor block size exceeds usize boundary",
            })?;
        if block_size == 0 || !dims[0].is_multiple_of(block_size) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "loaded tensor reshape row width must align to its quantization block",
            });
        }
        let dims = dims
            .iter()
            .map(|dim| checked_dim_to_i64(*dim))
            .collect::<Result<Vec<_>, _>>()?;
        let raw = unsafe {
            match dims.as_slice() {
                [ne0] => ffi::ggml_reshape_1d(self.context.raw.as_ptr(), input.raw.as_ptr(), *ne0),
                [ne0, ne1] => {
                    ffi::ggml_reshape_2d(self.context.raw.as_ptr(), input.raw.as_ptr(), *ne0, *ne1)
                }
                [ne0, ne1, ne2] => ffi::ggml_reshape_3d(
                    self.context.raw.as_ptr(),
                    input.raw.as_ptr(),
                    *ne0,
                    *ne1,
                    *ne2,
                ),
                [ne0, ne1, ne2, ne3] => ffi::ggml_reshape_4d(
                    self.context.raw.as_ptr(),
                    input.raw.as_ptr(),
                    *ne0,
                    *ne1,
                    *ne2,
                    *ne3,
                ),
                _ => unreachable!("rank was validated above"),
            }
        };
        NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
            GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            },
        )
    }

    /// Creates one read-only 2D descriptor over two adjacent loaded weight
    /// tensors without copying either payload. This is intentionally narrow:
    /// both tensors must already be live, contiguous rank-2 leaves in the same
    /// backend buffer, share the same type and row width, and the second byte
    /// range must start exactly where the first ends. `Ok(None)` means that the
    /// pack/backend layout cannot be fused and the caller should use its split
    /// graph; malformed live bindings fail closed.
    ///
    /// The returned descriptor aliases the loaded buffer, so both loaded
    /// tensors' `GgmlLoadedWeightContext` owner must outlive this arena and all
    /// graphs that reference it.
    pub(crate) fn try_fuse_adjacent_loaded_tensors_2d(
        &self,
        first: GgmlLoadedTensor,
        second: GgmlLoadedTensor,
        tensor_name: &'static str,
    ) -> Result<Option<GgmlStaticTensor>, GgmlCpuGraphError> {
        self.ensure_can_extend("fuse adjacent loaded tensors")?;
        let first_layout = unsafe { *(first.raw.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
        let second_layout = unsafe { *(second.raw.as_ptr() as *const ffi::GgmlTensorAllocPrefix) };
        if first_layout.buffer.is_null()
            || second_layout.buffer.is_null()
            || first_layout.data.is_null()
            || second_layout.data.is_null()
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "adjacent loaded tensor fusion requires live backend bindings",
            });
        }
        if !unsafe { ffi::ggml_is_contiguous(first.raw.as_ptr()) }
            || !unsafe { ffi::ggml_is_contiguous(second.raw.as_ptr()) }
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "adjacent loaded tensor fusion requires contiguous inputs",
            });
        }
        if first_layout.buffer != second_layout.buffer
            || first_layout.type_ != second_layout.type_
            || first_layout.ne[0] != second_layout.ne[0]
            || first_layout.ne[2..] != [1, 1]
            || second_layout.ne[2..] != [1, 1]
        {
            return Ok(None);
        }
        let first_bytes = unsafe { ffi::ggml_nbytes(first.raw.as_ptr()) };
        let second_bytes = unsafe { ffi::ggml_nbytes(second.raw.as_ptr()) };
        let first_start = first_layout.data as usize;
        let Some(first_end) = first_start.checked_add(first_bytes) else {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "adjacent loaded tensor fusion byte range overflowed",
            });
        };
        if first_end != second_layout.data as usize {
            return Ok(None);
        }
        let ne0 = usize::try_from(first_layout.ne[0]).map_err(|_| {
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "adjacent loaded tensor fusion row width exceeds usize",
            }
        })?;
        let first_ne1 = usize::try_from(first_layout.ne[1]).map_err(|_| {
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "adjacent loaded tensor fusion first row count exceeds usize",
            }
        })?;
        let second_ne1 = usize::try_from(second_layout.ne[1]).map_err(|_| {
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "adjacent loaded tensor fusion second row count exceeds usize",
            }
        })?;
        let ne1 =
            first_ne1
                .checked_add(second_ne1)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "adjacent loaded tensor fusion row count overflowed",
                })?;
        if self.require_direct_matmul_weight_support {
            validate_direct_matmul_weight_type(self.backend, first_layout.type_, tensor_name)?;
        }
        let raw = self.new_tensor_2d_typed(ne0, ne1, first_layout.type_, tensor_name)?;
        let combined_bytes = unsafe { ffi::ggml_nbytes(raw.raw.as_ptr()) };
        if combined_bytes
            != first_bytes.checked_add(second_bytes).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "adjacent loaded tensor fusion combined size overflowed",
                },
            )?
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "adjacent loaded tensor fusion changed the payload byte size",
            });
        }
        let status = unsafe {
            ffi::ggml_backend_tensor_alloc(first_layout.buffer, raw.raw.as_ptr(), first_layout.data)
        };
        if status != ffi::GGML_STATUS_SUCCESS {
            return Err(GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            });
        }
        Ok(Some(raw))
    }

    pub(crate) fn view_2d(
        &self,
        input: GgmlStaticTensor,
        ne0: usize,
        ne1: usize,
        nb1: usize,
        offset: usize,
        tensor_name: &'static str,
    ) -> Result<GgmlStaticTensor, GgmlCpuGraphError> {
        self.ensure_can_extend("ggml_view_2d")?;
        let element_size = self.static_element_size_bytes(self.static_tensor_type(input))?;
        if nb1
            != ne0
                .checked_mul(element_size)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "ggml_view_2d row stride overflows usize",
                })?
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d requires contiguous row stride",
            });
        }
        if !offset.is_multiple_of(element_size) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d offset must align to tensor element size",
            });
        }
        let start = offset / element_size;
        let count = ne0
            .checked_mul(ne1)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d shape overflows usize",
            })?;
        let span = count
            .checked_add(start)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d span overflows usize",
            })?;
        if self.static_tensor_nelements(input)? < span {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "ggml_view_2d span exceeds source tensor elements",
            });
        }
        let ne0_i64 = checked_dim_to_i64(ne0)?;
        let ne1_i64 = checked_dim_to_i64(ne1)?;
        let raw = unsafe {
            ffi::ggml_view_2d(
                self.context.raw.as_ptr(),
                input.raw.as_ptr(),
                ne0_i64,
                ne1_i64,
                nb1,
                offset,
            )
        };
        NonNull::new(raw).map(|raw| GgmlStaticTensor { raw }).ok_or(
            GgmlCpuGraphError::TensorAllocationFailed {
                tensor: tensor_name,
            },
        )
    }

    pub(crate) fn allocate_backend_buffer(&mut self) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()
    }

    /// Initialize a contiguous tensor through the existing checked transfer
    /// path. One read-only block serves all layers and sequence widths.
    pub(crate) fn zero_tensor_bytes(
        &mut self,
        tensor: GgmlStaticTensor,
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        static ZERO: [u8; 64 * 1024] = [0; 64 * 1024];
        // SAFETY: the tensor metadata lives in this arena for the whole call.
        let bytes = unsafe { ffi::ggml_nbytes(tensor.raw.as_ptr()) };
        for offset in (0..bytes).step_by(ZERO.len()) {
            if crate::ggml_runtime::thread_job_cancel_requested() {
                return Err(GgmlCpuGraphError::Aborted);
            }
            let count = ZERO.len().min(bytes - offset);
            self.set_bytes_slice_with_offset(tensor, offset, &ZERO[..count], tensor_name)?;
        }
        Ok(())
    }

    pub(crate) fn set_f16_bits_slice(
        &mut self,
        tensor: GgmlStaticTensor,
        values: &[u16],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let expected = values.len().checked_mul(F16_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            expected,
            tensor_name,
            false,
        )
    }

    pub(crate) fn set_bytes_slice(
        &mut self,
        tensor: GgmlStaticTensor,
        values: &[u8],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            values.len(),
            tensor_name,
            false,
        )
    }

    pub(crate) fn set_f32_slice(
        &mut self,
        tensor: GgmlStaticTensor,
        values: &[f32],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let expected = values.len().checked_mul(F32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            expected,
            tensor_name,
            false,
        )
    }

    pub(crate) fn set_i32_slice(
        &mut self,
        tensor: GgmlStaticTensor,
        values: &[i32],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let actual_type = self.static_tensor_type(tensor);
        if actual_type != ffi::GGML_TYPE_I32 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "static tensor upload requires i32 tensor",
            });
        }
        let expected = values.len().checked_mul(I32_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            0,
            expected,
            tensor_name,
            false,
        )
    }

    pub(crate) fn set_f16_bits_slice_with_offset(
        &mut self,
        tensor: GgmlStaticTensor,
        offset_elements: usize,
        values: &[u16],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let offset_bytes = offset_elements.checked_mul(F16_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte offset overflow",
            },
        )?;
        let expected = values.len().checked_mul(F16_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            offset_bytes,
            expected,
            tensor_name,
            true,
        )
    }

    pub(crate) fn set_bytes_slice_with_offset(
        &mut self,
        tensor: GgmlStaticTensor,
        offset_bytes: usize,
        values: &[u8],
        tensor_name: &'static str,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        self.write_tensor_bytes_checked(
            tensor,
            values.as_ptr().cast::<c_void>(),
            offset_bytes,
            values.len(),
            tensor_name,
            true,
        )
    }

    #[cfg(test)]
    pub(crate) fn read_f16_bits_slice(
        &self,
        tensor: GgmlStaticTensor,
        expected_len: usize,
    ) -> Result<Vec<u16>, GgmlCpuGraphError> {
        let actual_type = self.static_tensor_type(tensor);
        if actual_type != ffi::GGML_TYPE_F16 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "static tensor read requires f16 tensor",
            });
        }
        let expected_nbytes = expected_len.checked_mul(F16_WIDTH_BYTES).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        let actual_nbytes = unsafe { ffi::ggml_nbytes(tensor.raw.as_ptr()) };
        if actual_nbytes != expected_nbytes {
            return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                expected: expected_nbytes,
                actual: actual_nbytes,
            });
        }
        let mut values = vec![0_u16; expected_len];
        let status = unsafe {
            read_tensor_bytes(
                tensor.raw.as_ptr(),
                values.as_mut_ptr().cast::<c_void>(),
                0,
                expected_nbytes,
            )
        };
        map_compute_status(status)?;
        Ok(values)
    }

    #[allow(dead_code)]
    pub(crate) fn set_weight_tensor_from_payload(
        &mut self,
        tensor: GgmlStaticTensor,
        payload: &GgufWeightTensorPayload<'_>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_backend_buffer()?;
        let actual_nbytes = unsafe { ffi::ggml_nbytes(tensor.raw.as_ptr()) };
        if actual_nbytes != payload.bytes.len() {
            return Err(GgmlCpuGraphError::TensorUploadByteSizeMismatch {
                tensor: payload.metadata.name.clone(),
                expected: payload.bytes.len(),
                actual: actual_nbytes,
            });
        }
        let actual_type =
            unsafe { *(tensor.raw.as_ptr() as *const ffi::GgmlTensorLayoutPrefix) }.type_;
        if actual_type != payload.element_type.ggml_type() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "weight tensor upload type does not match tensor type",
            });
        }
        let is_contiguous = unsafe { ffi::ggml_is_contiguous(tensor.raw.as_ptr()) };
        if !is_contiguous {
            return Err(GgmlCpuGraphError::TensorUploadRequiresContiguous {
                tensor: payload.metadata.name.clone(),
            });
        }
        unsafe {
            write_tensor_data(
                tensor.raw,
                payload.bytes.as_ptr().cast::<c_void>(),
                0,
                actual_nbytes,
            )?;
        }
        Ok(())
    }

    fn ensure_backend_buffer(&mut self) -> Result<(), GgmlCpuGraphError> {
        if self.buffer.is_none() {
            self.buffer = Some(GgmlBackendBufferGuard::allocate_with_usage(
                self.context.raw,
                self.backend,
                self.usage.backend_buffer_usage(),
            )?);
        }
        Ok(())
    }

    fn ensure_can_extend(&self, step: &'static str) -> Result<(), GgmlCpuGraphError> {
        if self.buffer.is_some() {
            return Err(GgmlCpuGraphError::GraphFrozenAfterAllocation { step });
        }
        Ok(())
    }

    fn static_tensor_layout_prefix(&self, tensor: GgmlStaticTensor) -> ffi::GgmlTensorLayoutPrefix {
        unsafe { *(tensor.raw.as_ptr() as *const ffi::GgmlTensorLayoutPrefix) }
    }

    fn static_tensor_type(&self, tensor: GgmlStaticTensor) -> i32 {
        self.static_tensor_layout_prefix(tensor).type_
    }

    fn static_tensor_nelements(
        &self,
        tensor: GgmlStaticTensor,
    ) -> Result<usize, GgmlCpuGraphError> {
        let nelements = unsafe { ffi::ggml_nelements(tensor.raw.as_ptr()) };
        usize::try_from(nelements).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
            reason: "tensor element count exceeds usize boundary",
        })
    }

    fn static_element_size_bytes(&self, type_: i32) -> Result<usize, GgmlCpuGraphError> {
        match type_ {
            ffi::GGML_TYPE_F16 => Ok(F16_WIDTH_BYTES),
            ffi::GGML_TYPE_F32 => Ok(F32_WIDTH_BYTES),
            ffi::GGML_TYPE_I32 => Ok(I32_WIDTH_BYTES),
            _ => Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor type is not supported for ggml_view_2d",
            }),
        }
    }

    fn write_tensor_bytes_checked(
        &self,
        tensor: GgmlStaticTensor,
        data_ptr: *const c_void,
        offset: usize,
        expected_nbytes: usize,
        tensor_name: &'static str,
        allow_partial: bool,
    ) -> Result<(), GgmlCpuGraphError> {
        let actual_nbytes = unsafe { ffi::ggml_nbytes(tensor.raw.as_ptr()) };
        let end =
            offset
                .checked_add(expected_nbytes)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "tensor byte range overflow",
                })?;
        if !allow_partial && offset == 0 && actual_nbytes != expected_nbytes {
            return Err(GgmlCpuGraphError::InputByteSizeMismatch {
                tensor: tensor_name,
                expected: expected_nbytes,
                actual: actual_nbytes,
            });
        }
        if end > actual_nbytes {
            return Err(GgmlCpuGraphError::TensorByteRangeOutOfBounds {
                tensor: tensor_name,
                offset,
                len: expected_nbytes,
                nbytes: actual_nbytes,
            });
        }
        let is_contiguous = unsafe { ffi::ggml_is_contiguous(tensor.raw.as_ptr()) };
        if !is_contiguous {
            return Err(GgmlCpuGraphError::TensorUploadRequiresContiguous {
                tensor: tensor_name.to_string(),
            });
        }
        unsafe {
            write_tensor_data(tensor.raw, data_ptr, offset, expected_nbytes)?;
        }
        Ok(())
    }
}

fn backend_supports_host_import_weight_buffer(backend: NonNull<c_void>) -> bool {
    #[cfg(test)]
    if TEST_FORCE_COPIED_WEIGHT_BINDING.with(Cell::get) {
        return false;
    }
    let device_raw = unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) };
    let Some(device_raw) = NonNull::new(device_raw) else {
        return false;
    };
    let mut props = ffi::GgmlBackendDevProps {
        name: ptr::null(),
        description: ptr::null(),
        memory_free: 0,
        memory_total: 0,
        type_: 0,
        device_id: ptr::null(),
        caps: ffi::GgmlBackendDevCaps::default(),
    };
    unsafe { ffi::ggml_backend_dev_get_props(device_raw.as_ptr(), &mut props) };
    props.caps.buffer_from_host_ptr
}

fn maybe_allocate_weight_buffer_from_host_ptr(
    backend: NonNull<c_void>,
    reader: &GgufTensorDataReader,
) -> Result<
    Option<(
        GgmlBackendBufferGuard,
        std::sync::Arc<Mmap>,
        Option<PackWeightResidencyHandle>,
    )>,
    GgmlCpuGraphError,
> {
    if !backend_supports_host_import_weight_buffer(backend) {
        return Ok(None);
    }
    let device_raw = unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) };
    let Some(device_raw) = NonNull::new(device_raw) else {
        return Ok(None);
    };
    let mmap = reader.backing_mmap();
    let host_ptr = mmap.as_ptr().cast::<c_void>();
    let native_allocate = || {
        let raw = unsafe {
            ffi::ggml_backend_dev_buffer_from_host_ptr(
                device_raw.as_ptr(),
                host_ptr.cast_mut(),
                mmap.len(),
                0,
            )
        };
        let raw = NonNull::new(raw).ok_or(())?;
        unsafe {
            ffi::ggml_backend_buffer_set_usage(raw.as_ptr(), ffi::GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        };
        Ok(GgmlRawBackendBufferGuard {
            raw,
            released: false,
        })
    };

    let requested_bytes =
        u64::try_from(mmap.len()).map_err(|_| GgmlCpuGraphError::MemoryAdmission {
            operation: "weight-host-import/describe",
            reason: "mapped weight bytes exceed u64".to_owned(),
        })?;

    // Shared residency: charge SystemMemory once per open mapping identity.
    // Subsequent stage binds of the same Arc<Mmap> join with zero incremental.
    // The HOST_IMPORT quote below sets currently_allocated_bytes so the backend
    // reports reuse (zero incremental claim); the residency lease is the sole
    // SystemMemory charge for this mapping.
    let residency =
        match crate::models::native_execution_services::current_native_execution_memory_broker() {
            Some(broker) => {
                // Live host snapshot. FILE_BACKED residency uses observed_peak=0 so an
                // already-open reclaimable mapping does not need free >= pack size;
                // free=total would bypass real unreclaimable host pressure and is
                // forbidden. Policy still charges full pack size for multi-pack
                // fail-closed.
                let total = crate::host::host_total_memory_bytes()
                    .or_else(crate::host::host_available_memory_bytes)
                    .unwrap_or(requested_bytes)
                    .max(1);
                let free = crate::host::host_available_memory_bytes()
                    .unwrap_or(total)
                    .min(total);
                let candidate = DeviceMemorySnapshot {
                    free_bytes: free,
                    total_bytes: total,
                    confidence: MemoryObservationConfidence::DeviceSnapshot,
                };
                let Ok(snapshot) = candidate.normalized() else {
                    // Snapshot unusable: fall through to ordinary weight buffer.
                    return Ok(None);
                };
                match broker.acquire_open_pack_weight_residency(
                    MemoryDomainKey::SystemMemory,
                    Arc::clone(&mmap),
                    snapshot,
                    crate::models::native_execution_services::current_memory_reservation_cohort_id(
                    ),
                ) {
                    Ok((handle, incremental)) => {
                        crate::stage_timing::log_detail_event(
                            "ggml_runtime",
                            format_args!(
                                "stage=weight_residency pack_bytes={requested_bytes} incremental_bytes={incremental}"
                            ),
                        );
                        Some(handle)
                    }
                    Err(source) => {
                        // Residency is the only SystemMemory-safe path for a large
                        // pack host-import. Falling back to allocate_weights would
                        // try to copy the full pack into a backend buffer and is
                        // strictly more expensive — fail closed on budget errors.
                        return Err(GgmlCpuGraphError::MemoryAdmission {
                            operation: "weight-host-import/residency",
                            reason: source.to_string(),
                        });
                    }
                }
            }
            None => {
                #[cfg(test)]
                {
                    None
                }
                #[cfg(not(test))]
                {
                    // Production always installs the process broker; without it we
                    // cannot prove residency accounting, so skip host-import.
                    return Ok(None);
                }
            }
        };

    // Reuse quote: currently_allocated == requested => backend incremental 0.
    let request = ffi::GgmlBackendMemoryRequestV1 {
        kind: ffi::GGML_BACKEND_MEMORY_REQUEST_HOST_IMPORT,
        usage: ffi::GGML_BACKEND_BUFFER_USAGE_WEIGHTS as u32,
        request_id: 1,
        backend: backend.as_ptr(),
        host_ptr,
        requested_bytes,
        currently_allocated_bytes: requested_bytes,
        ..Default::default()
    };
    let semantics = NativeMemoryClaimSemantics {
        resource_id: "pack-weight-host-import".to_owned(),
        lifetime: AllocationLifetime::PackShared,
        phases: PhaseSet::ALL,
    };
    let attempt = allocate_native_buffer_with_admission(
        "weight-host-import",
        backend,
        request,
        semantics,
        false,
        || {
            native_allocate().map_err(|()| GgmlCpuGraphError::BackendBufferAllocationFailed {
                backend: backend_name(backend),
            })
        },
    );

    // Host import is a zero-copy optimization, not a semantic requirement.
    // If native import fails after residency was acquired, drop the handle
    // (last owner refunds) and let the caller fall back to a backend buffer.
    let Some(buffer) = attempt.ok() else {
        return Ok(None);
    };
    Ok(Some((buffer, mmap, residency)))
}

fn validate_direct_backend_matmul_weight_support(
    context: NonNull<c_void>,
    backend: NonNull<c_void>,
    path: &Path,
) -> Result<(), GgmlCpuGraphError> {
    let device_raw = unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) };
    let Some(device_raw) = NonNull::new(device_raw) else {
        return Ok(());
    };
    let mut unsupported = Vec::new();
    let mut tensor_raw = unsafe { ffi::ggml_get_first_tensor(context.as_ptr()) };
    while let Some(raw) = NonNull::new(tensor_raw) {
        let layout = unsafe { *(raw.as_ptr() as *const ffi::GgmlTensorLayoutPrefix) };
        if is_loaded_matmul_weight_candidate(layout)
            && !crate::ggml_runtime::backend::device_supports_matmul_for_type(
                device_raw,
                layout.type_,
            )
        {
            let name = unsafe { cstr_lossy(ffi::ggml_get_name(raw.as_ptr())) };
            unsupported.push(format!("{name}:{}", ggml_type_name_lossy(layout.type_)));
        }
        tensor_raw = unsafe { ffi::ggml_get_next_tensor(context.as_ptr(), raw.as_ptr()) };
    }
    if unsupported.is_empty() {
        return Ok(());
    }
    Err(GgmlCpuGraphError::LoadedWeightContextFailed {
        reason: format!(
            "direct GPU backend cannot mul_mat one or more 2-D weight types in {}; \
             disable this model stage's GPU lane or enable a scheduler-backed fallback before loading: {}",
            path.display(),
            unsupported.join(", ")
        ),
    })
}

pub(super) fn validate_direct_matmul_weight_type(
    backend: NonNull<c_void>,
    ggml_type: c_int,
    tensor_name: &'static str,
) -> Result<(), GgmlCpuGraphError> {
    let device_raw = unsafe { ffi::ggml_backend_get_device(backend.as_ptr()) };
    let Some(device_raw) = NonNull::new(device_raw) else {
        return Ok(());
    };
    if crate::ggml_runtime::backend::device_supports_matmul_for_type(device_raw, ggml_type) {
        return Ok(());
    }
    Err(GgmlCpuGraphError::LoadedWeightContextFailed {
        reason: format!(
            "direct GPU backend cannot mul_mat tensor '{tensor_name}' with ggml type {}; \
             disable this model stage's GPU lane or use a supported quantization",
            ggml_type_name_lossy(ggml_type)
        ),
    })
}

pub(super) fn is_loaded_matmul_weight_candidate(layout: ffi::GgmlTensorLayoutPrefix) -> bool {
    layout.ne[0] > 0
        && layout.ne[1] > 0
        && layout.ne[2] == 1
        && layout.ne[3] == 1
        && crate::ggml_runtime::backend::is_known_matmul_weight_type(layout.type_)
}
