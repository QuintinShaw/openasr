#[cfg(test)]
mod tests;

use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgmlDecodeReuseMode;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_execution_lane_key, current_memory_reservation_cohort_id,
    current_native_execution_memory_broker, selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    PreparedRuntimeCache, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
};
use crate::models::system_memory_owner::{SystemMemoryOwnerError, reserve_host_activation};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

type Model = LoadedModel<PackWeightResidencyHandle>;
type Key = (
    PackContentKey,
    ExecutionLaneKey,
    crate::StrongFileIdentity,
    GgmlDecodeReuseMode,
);
pub(super) struct State {
    pub(super) runtime: ParakeetCtcPreparedRuntime,
    // Drop the graph before releasing its immutable binding and residency charge.
    _model: PreparedRuntimeHandle<Model>,
    retained: u64,
}

// Unlike runtime checkouts, a model build must wake its waiters immediately,
// not when the enclosing candidate commits after inference. The host cache
// owns publication; this only bounds cancellation latency on a cold miss.
type Generation = (String, crate::StrongFileIdentity);
#[derive(Default)]
struct ColdBuilds {
    // Waiters can outlive both the builder and the host cache slot. Keep a
    // revocable ticket only for requests still acquiring a binding.
    tickets: Mutex<HashMap<String, Weak<AtomicBool>>>,
    active: Mutex<HashMap<Generation, Arc<Condvar>>>,
}

struct Building<'a>(&'a ColdBuilds, Generation);

impl Drop for Building<'_> {
    fn drop(&mut self) {
        let mut builds = self
            .0
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(wake) = builds.remove(&self.1) {
            wake.notify_all();
        }
    }
}

impl ColdBuilds {
    fn ticket(&self, id: &str) -> Arc<AtomicBool> {
        let mut tickets = self
            .tickets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tickets.retain(|_, ticket| ticket.strong_count() != 0);
        if let Some(ticket) = tickets.get(id).and_then(Weak::upgrade) {
            return ticket;
        }
        let ticket = Arc::new(AtomicBool::new(false));
        tickets.insert(id.to_owned(), Arc::downgrade(&ticket));
        ticket
    }

    fn invalidate(&self, id: Option<&str>) {
        let mut tickets = self
            .tickets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tickets.retain(|key, ticket| {
            if id.is_some_and(|id| id != key) {
                return true;
            }
            if let Some(ticket) = ticket.upgrade() {
                ticket.store(true, Ordering::Release);
            }
            false
        });
    }

    fn prepare<T>(
        &self,
        source: &crate::GgmlRuntimeSource,
        control: &crate::TranscriptionControl,
        revoked: &AtomicBool,
        build: impl FnOnce() -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        let key = (
            source.content_id().to_owned(),
            source.strong_file_identity(),
        );
        let mut builds = self
            .active
            .lock()
            .map_err(|_| "model build lock poisoned".to_string())?;
        loop {
            if control.is_canceled() {
                return Err("transcription canceled waiting for model".into());
            }
            if revoked.load(Ordering::Acquire) {
                return Ok(None);
            }
            let Some(wake) = builds.get(&key).cloned() else {
                builds.insert(key.clone(), Arc::new(Condvar::new()));
                drop(builds);
                let _building = Building(self, key);
                let result = build()?;
                if revoked.load(Ordering::Acquire) {
                    return Ok(None);
                }
                return Ok(Some(result));
            };
            // Cancellation does not signal this condition variable. Use the
            // same cancellation check interval as the exclusive owner pool.
            builds = wake
                .wait_timeout(builds, std::time::Duration::from_millis(25))
                .map_err(|_| "model build lock poisoned".to_string())?
                .0;
        }
    }
}

pub(super) struct CpuCache {
    cold: ColdBuilds,
    sessions: SessionPool<Key, State>,
    models: PreparedRuntimeCache<Model>,
}

// A display path can be retargeted to another copy after verification. Only
// open the store's own object for comparison; graph bytes come from preflight.
fn sealed(source: &crate::GgmlRuntimeSource) -> Option<()> {
    let id = source.trusted_store_content_id()?;
    if id != source.content_id()
        || source.package_probe().format != crate::GgmlPackageFormat::GgufCompatible
    {
        return None;
    }
    let root = crate::content_store::default_models_root()?;
    let path = crate::content_store::object_path(&root, id.strip_prefix("sha256:")?).ok()?;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // The store path can be replaced by a FIFO after verification.
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = options.open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || !metadata.permissions().readonly() {
        return None;
    }
    (crate::StrongFileIdentity::of_file(&file, &metadata)? == source.strong_file_identity())
        .then_some(())
}

fn load(proof: &GgufRuntimeSourcePreflight) -> Result<Model, String> {
    let source = &proof.runtime_source;
    // No catalog allowlist: authenticate the held bytes once per cold binding.
    if source.freshly_hashed_content_id() != source.content_id() {
        return Err("sealed pack digest mismatch".into());
    }
    let capacity = |reason| {
        SystemMemoryOwnerError::capacity_failure("parakeet_ctc_residency", reason).to_string()
    };
    let broker = current_native_execution_memory_broker()
        .ok_or_else(|| capacity("no injected memory broker"))?;
    let snapshot = DeviceMemorySnapshot {
        free_bytes: crate::host::host_available_memory_bytes()
            .ok_or_else(|| capacity("host available memory unavailable"))?,
        total_bytes: crate::host::host_total_memory_bytes()
            .ok_or_else(|| capacity("host total memory unavailable"))?,
        confidence: MemoryObservationConfidence::DeviceSnapshot,
    };
    let cohort = current_memory_reservation_cohort_id();
    let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
        broker.acquire_open_pack_weight_residency(
            MemoryDomainKey::SystemMemory,
            source.backing_mmap(),
            snapshot,
            cohort,
        )
    })?;
    Ok(LoadedModel {
        preflight: proof.clone(),
        weights,
    })
}

impl CpuCache {
    pub(super) fn new(limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-parakeet-ctc-cpu", limits),
            models: PreparedRuntimeCache::default(),
            cold: ColdBuilds::default(),
        }
    }
    pub(super) fn clear(&self) {
        self.cold.invalidate(None);
        self.models.clear();
        self.sessions.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        // Invalidate bindings first; the pool epoch covers builds already quoted.
        self.cold.invalidate(Some(id));
        self.models.evict_content_id(id);
        self.sessions
            .evict_where(|(key, ..)| key.pack_content_id == id);
    }
    fn model(
        &self,
        pack: &crate::models::pack_verifier::VerifiedPack,
        control: &crate::TranscriptionControl,
    ) -> Result<Option<PreparedRuntimeHandle<Model>>, String> {
        let proof = pack.preflight();
        let source = &proof.runtime_source;
        let revoked = self.cold.ticket(source.content_id());
        if pack.model_architecture() != crate::arch::PARAKEET_CTC_GGML_ARCHITECTURE_ID
            || sealed(source).is_none()
        {
            return Ok(None);
        }
        if let Some(model) = self.models.ready(source) {
            return Ok(Some(model));
        }
        let mut stale = false;
        let result = self.cold.prepare(source, control, &revoked, || {
            self.models.get_or_try_insert_with(
                source,
                PreparedRuntimeQuoteContext {
                    model_architecture: crate::arch::PARAKEET_CTC_GGML_ARCHITECTURE_ID,
                    metadata: &proof.metadata,
                    tensor_index: &proof.tensor_index,
                    backend: GgmlCpuGraphBackend::Cpu,
                },
                || {
                    // The cache now owns a slot: a later eviction detaches
                    // it, while an earlier one must prevent a fresh load.
                    if revoked.load(Ordering::Acquire) {
                        stale = true;
                        return Err("model evicted before load".into());
                    }
                    load(proof)
                },
                || "parakeet-ctc model cache poisoned".into(),
                |e| e.to_string(),
            )
        });
        if stale { Ok(None) } else { result }
    }

    // Called inside the cold session quote, after the pool captured its epoch.
    // A queued request can outlive eviction and even a reload of the same file.
    fn current(&self, model: &PreparedRuntimeHandle<Model>) -> bool {
        self.models
            .ready(&model.preflight.runtime_source)
            .is_some_and(|ready| Arc::ptr_eq(&ready, model))
    }

    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<Session<Key, State>>, String> {
        let backend = request.resolved_runtime.backend();
        if backend != GgmlCpuGraphBackend::Cpu
            || request.request_options.serve_batch.enabled()
            || request.request_options.adapter_path.is_some()
            || selection_evidence_requested()
        {
            return Ok(None);
        }
        let control = &request.execution_context.control;
        if control.is_canceled() {
            return Err("transcription canceled".into());
        }
        let _demand = CpuSessionDemand::preparing();
        let Some(model) = self.model(&request.verified_pack, control)? else {
            return Ok(None);
        };
        let proof = &model.preflight;
        let source = &proof.runtime_source;
        let content_id = source.content_id();
        let key = (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(backend),
            source.strong_file_identity(),
            request.resolved_runtime.reuse_mode(),
        );
        // One graph configuration covers the whole utterance.
        let config = super::super::graph_config::parakeet_ctc_encoder_graph_config(backend);
        let owner = Arc::clone(&model);
        let metadata =
            parse_parakeet_ctc_execution_metadata(&proof.metadata).map_err(|e| e.to_string())?;
        let (quote, plan) = parakeet_ctc_runtime_system_memory_quote(
            &proof.metadata,
            &proof.tensor_index,
            metadata,
            content_id,
        )
        .map_err(|e| e.to_string())?;
        let peak = quote.peak_bytes;
        let mut stale = false;
        let session = self.sessions.checkout_session(
            key,
            SessionRequest {
                content_id,
                control,
                cpu: Some([config; 2]),
                max_sessions: PARAKEET_CTC_RUNTIME_MAX_INSTANCES_PER_KEY,
            },
            || {
                if !self.current(&model) {
                    stale = true;
                    return Err("model evicted during checkout".into());
                }
                Ok(quote)
            },
            move || {
                let reader = build_runtime_tensor_reader_from_preflight(&owner.preflight)
                    .map_err(|e| e.to_string())?;
                let (runtime, actual, retained) =
                    build_runtime(&owner.preflight, &reader, metadata, backend, plan)?;
                if actual > peak {
                    return Err(SystemMemoryOwnerError::capacity_failure(
                        "parakeet_ctc_cpu",
                        "measured build exceeded reservation",
                    )
                    .to_string());
                }
                Ok(State {
                    runtime,
                    _model: owner,
                    retained,
                })
            },
            |state| Ok(state.retained),
            |e| e.to_string(),
        );
        // Finish an evicted request through the request-local, non-retaining path.
        if stale && !control.is_canceled() {
            Ok(None)
        } else {
            session.map(Some)
        }
    }
}
