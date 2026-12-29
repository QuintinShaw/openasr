use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryOwnerError, reserve_host_activation};
use std::sync::{Condvar, Mutex, OnceLock};

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Error = MossTdExecutorError;
type Key = (
    MossTdUnifiedRuntimeCacheKey,
    crate::StrongFileIdentity,
    crate::ggml_runtime::GgmlDecodeReuseMode,
);
pub(super) type Lease = Session<Key, State>;
type Prepared = PreparedRuntimeHandle<MossTdPreparedRuntime>;

struct Model {
    binding: Binding,
    prepared: Prepared,
    adaptor: Arc<MossAdaptorWeights>,
}

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("moss-td-cpu-model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let proof =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let adaptor = MossAdaptorWeights::system_memory_quote(context.tensor_index, id)?;
        let prepared = MossTdPreparedRuntime::system_memory_quote(context, id)?;
        let total = |a: u64, b: u64| {
            proof
                .checked_add(a)
                .and_then(|v| v.checked_add(b))
                .ok_or_else(|| capacity("model size overflow"))
        };
        SystemMemoryAllocationQuote::new(
            format!("moss-td-cpu-model:{id}"),
            total(adaptor.peak_bytes, prepared.peak_bytes)?,
            total(adaptor.retained_bytes, prepared.retained_bytes)?,
        )
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.binding.preflight;
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add(
            Binding::binding_bytes(&p.metadata, &p.tensor_index, p.runtime_source.content_id())?,
            "MOSS proof",
        )?;
        bytes.add(
            self.prepared.retained_system_memory_bytes()?,
            "MOSS prepared",
        )?;
        bytes.add(self.adaptor.retained_system_memory_bytes()?, "MOSS adaptor")?;
        Ok(bytes.finish())
    }
}

fn ownership(reason: impl ToString) -> Error {
    Error::RuntimeOwnershipFailed {
        stage: "cpu-model",
        reason: reason.to_string(),
    }
}

fn load(p: &crate::GgufRuntimeSourcePreflight) -> Result<Model, Error> {
    let broker = current_native_execution_memory_broker()
        .ok_or_else(|| ownership("no injected memory broker"))?;
    let snapshot = DeviceMemorySnapshot {
        free_bytes: crate::host::host_available_memory_bytes()
            .ok_or_else(|| ownership("host available memory unavailable"))?,
        total_bytes: crate::host::host_total_memory_bytes()
            .ok_or_else(|| ownership("host total memory unavailable"))?,
        confidence: MemoryObservationConfidence::DeviceSnapshot,
    };
    let mapping = p.runtime_source.backing_mmap();
    let cohort = current_memory_reservation_cohort_id();
    let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
        broker.acquire_open_pack_weight_residency(
            MemoryDomainKey::SystemMemory,
            Arc::clone(&mapping),
            snapshot,
            cohort,
        )
    })
    .map_err(ownership)?;
    let prepared =
        build_moss_td_prepared_runtime(p, GgmlCpuGraphBackend::Cpu).map_err(|error| {
            Error::PreparedRuntimeFailed {
                reason: error.to_string(),
            }
        })?;
    let reader =
        crate::ggml_runtime::build_runtime_tensor_reader_from_preflight(p).map_err(ownership)?;
    let adaptor = load_adaptor(&reader, &prepared)?;
    Ok(Model {
        binding: LoadedModel {
            preflight: p.clone(),
            weights,
        },
        // The outer model transaction charges all three immutable components.
        prepared: Arc::new(SystemMemoryOwner::without_allocation(prepared)),
        adaptor,
    })
}

fn prompt_slot(id: &str) -> Option<&'static OnceLock<usize>> {
    static FP16: OnceLock<usize> = OnceLock::new();
    static Q8: OnceLock<usize> = OnceLock::new();
    match id {
        "sha256:648fe154f4dc536d3b11b3561a0bd92fc54be5031da71150f32e451503ff8891" => Some(&FP16),
        "sha256:137f8283052fced1192af6aa80c3bf984b37d3b19c82803a63f57025b76626ee" => Some(&Q8),
        _ => None,
    }
}

pub(in crate::models::moss_transcribe_diarize) fn qualified_source(
    source: &crate::GgmlRuntimeSource,
) -> Option<&'static OnceLock<usize>> {
    let id = source.trusted_store_content_id()?;
    let slot = prompt_slot(&id)?;
    if id != source.content_id() {
        return None;
    }
    matches_sealed_generation(&crate::content_store::default_models_root()?, source)?;
    Some(slot)
}

// A display path may now point to a sealed copy. Compare the store's own
// read-only object with the handle that actually backs the preflight.
fn matches_sealed_generation(
    root: &std::path::Path,
    source: &crate::GgmlRuntimeSource,
) -> Option<()> {
    let path =
        crate::content_store::object_path(root, source.content_id().strip_prefix("sha256:")?)
            .ok()?;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_NOCTTY);
    }
    let file = options.open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || !metadata.permissions().readonly() {
        return None;
    }
    (crate::StrongFileIdentity::of_file(&file, &metadata)? == source.strong_file_identity())
        .then_some(())
}

pub(super) struct State {
    pub(super) graphs: MossTdUnifiedActorState,
    _model: PreparedRuntimeHandle<Model>,
}

// PreparedRuntimeCache waits unconditionally on a building slot. Keep peers
// outside that wait, but release them at publication, not at session return.
#[derive(Default)]
struct ModelLoads {
    active: Mutex<std::collections::HashSet<crate::StrongFileIdentity>>,
    published: Condvar,
}

struct Loading<'a>(&'a ModelLoads, crate::StrongFileIdentity);

impl Drop for Loading<'_> {
    fn drop(&mut self) {
        if let Ok(mut active) = self.0.active.lock() {
            active.remove(&self.1);
        }
        self.0.published.notify_all();
    }
}

impl ModelLoads {
    fn enter(
        &self,
        source: &crate::GgmlRuntimeSource,
        control: &crate::TranscriptionControl,
    ) -> Result<Loading<'_>, Error> {
        let key = source.strong_file_identity();
        loop {
            if matches!(
                control.wait_at_slice_boundary(),
                crate::SliceBoundaryControl::Canceled
            ) {
                return Err(ownership("transcription canceled waiting for CPU model"));
            }
            let mut active = self
                .active
                .lock()
                .map_err(|_| ownership("CPU load lock poisoned"))?;
            if active.insert(key) {
                return Ok(Loading(self, key));
            }
            // Cancel wakes the request control, not the publication condvar.
            drop(
                self.published
                    .wait_timeout(active, std::time::Duration::from_millis(25))
                    .map_err(|_| ownership("CPU load wait poisoned"))?,
            );
        }
    }
}

// Pool epochs only cover requests that have already reserved a pool slot.
// Carry the model generation across both the load and CPU permit queues.
#[derive(Default)]
struct Generation(std::sync::atomic::AtomicBool);

impl Generation {
    fn invalidate(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }

    // Store replacement and permission changes need not trigger local eviction.
    fn recheck(&self, source: &crate::GgmlRuntimeSource) -> Result<(), Error> {
        let sealed = crate::content_store::default_models_root()
            .and_then(|root| matches_sealed_generation(&root, source));
        self.check()?;
        sealed.ok_or_else(|| ownership("sealed CPU model changed during checkout"))
    }

    fn check(&self) -> Result<(), Error> {
        if self.0.load(std::sync::atomic::Ordering::Acquire) {
            return Err(ownership("CPU model evicted during checkout"));
        }
        Ok(())
    }
}

pub(super) struct Cache {
    generations: Mutex<std::collections::HashMap<String, Arc<Generation>>>,
    loads: ModelLoads,
    sessions: SessionPool<Key, State>,
    models: PreparedRuntimeCache<Model>,
}

impl Cache {
    pub(super) fn new(limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits) -> Self {
        Self {
            generations: Mutex::default(),
            loads: ModelLoads::default(),
            sessions: SessionPool::new("openasr-moss-cpu", limits),
            models: PreparedRuntimeCache::default(),
        }
    }
    fn generation(&self, id: &str) -> Result<Arc<Generation>, Error> {
        let mut generations = self
            .generations
            .lock()
            .map_err(|_| ownership("CPU generation lock poisoned"))?;
        Ok(Arc::clone(generations.entry(id.to_owned()).or_default()))
    }

    pub(super) fn clear(&self) {
        let mut generations = self.generations.lock().unwrap_or_else(|e| e.into_inner());
        for (_, generation) in generations.drain() {
            generation.invalidate();
        }
        self.sessions.clear();
        self.models.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        let mut generations = self.generations.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(generation) = generations.remove(id) {
            generation.invalidate();
        }
        self.sessions
            .evict_where(|(k, ..)| k.content.pack_content_id == id);
        self.models.evict_content_id(id);
    }
    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<(Prepared, Lease)>, Error> {
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let p = request.runtime_source_preflight();
        let options = &request.request_options;
        if backend != GgmlCpuGraphBackend::Cpu
            || options.serve_batch.enabled()
            || selection_evidence_requested()
            || crate::adapter_pack::active_adapter_path(options.adapter_path.as_deref()).is_some()
            || prompt_slot(p.runtime_source.content_id()).is_none()
        {
            return Ok(None);
        }
        let enc = moss_td_encoder_graph_config(backend);
        let dec = moss_td_runtime_graph_config(backend);
        if !crate::models::graph_runtime_config::prefer_shared_cpu_owner(
            backend,
            enc,
            dec,
            runtime.reuse_mode(),
        ) {
            return Ok(None);
        }
        let generation = self.generation(p.runtime_source.content_id())?;
        if qualified_source(&p.runtime_source).is_none() {
            // A raced eviction must not repopulate the fallback pool either.
            generation.check()?;
            return Ok(None);
        }
        let _demand = CpuSessionDemand::preparing();
        let model = if let Some(model) = self.models.ready(&p.runtime_source) {
            model
        } else {
            let _loading = self
                .loads
                .enter(&p.runtime_source, &request.execution_context.control)?;
            self.models.get_or_try_insert_with(
                &p.runtime_source,
                PreparedRuntimeQuoteContext {
                    model_architecture: request.selected_family.model_architecture,
                    metadata: &p.metadata,
                    tensor_index: &p.tensor_index,
                    backend,
                },
                || {
                    generation.recheck(&p.runtime_source)?;
                    let model = load(p)?;
                    generation.recheck(&p.runtime_source)?;
                    Ok(model)
                },
                || ownership("CPU model cache poisoned"),
                ownership,
            )?
        };
        generation.check()?;
        let source = &model.binding.preflight.runtime_source;
        let id = source.content_id();
        let key = MossTdUnifiedRuntimeCacheKey {
            content: PackContentKey::for_runtime_source(source),
            lane: current_execution_lane_key(backend),
            encoder_profile: enc.into(),
            decoder_profile: dec.into(),
            native_gqa: runtime.native_gqa_capability(),
            output_plan: runtime.output_plan(),
        };
        let owner = Arc::clone(&model);
        let session = self.sessions.checkout_session(
            (key, source.strong_file_identity(), runtime.reuse_mode()),
            SessionRequest {
                content_id: id,
                control: &request.execution_context.control,
                cpu: Some([enc, dec]),
                max_sessions: MOSS_TD_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            },
            || {
                // The pool has reserved its epoch now. Later evictions will
                // invalidate the checkout even if the build is still running.
                generation.recheck(&p.runtime_source)?;
                let bytes = MossTdDecoderRuntime::quoted_resident_system_memory_bytes(
                    &model.prepared.decoder_plan,
                )
                .map_err(ownership)?;
                SystemMemoryAllocationQuote::new(format!("moss-td-cpu-session:{id}"), bytes, bytes)
                    .map_err(ownership)
            },
            move || {
                let p = &owner.binding.preflight;
                let prepared = &owner.prepared;
                let encoder = MossEncoderRuntime::new_with_prepared_weights_from_preflight(
                    p,
                    Arc::clone(&prepared.encoder_weights),
                    Some(Arc::clone(&owner.adaptor)),
                    enc,
                )
                .map_err(|error| Error::EncoderFailed {
                    reason: error.to_string(),
                })?;
                let decoder = MossTdDecoderRuntime::new_with_prepared_state_from_preflight(
                    p,
                    prepared.decoder_metadata,
                    Arc::clone(&prepared.decoder_plan),
                    Arc::clone(&prepared.logits_head),
                    Arc::clone(&prepared.token_embedding),
                    dec,
                    runtime,
                )
                .map_err(|error| Error::DecoderFailed {
                    reason: error.to_string(),
                })?;
                Ok(State {
                    graphs: MossTdUnifiedActorState {
                        encoder,
                        decoder,
                        _prepared_owner: Arc::clone(prepared),
                    },
                    _model: owner,
                })
            },
            |state| state.graphs.decoder.resident_system_memory_bytes(),
            |error| MossTdGgmlExecutor::map_actor_error("cpu-session", error),
        )?;
        // Idle hits also wait for permits, but bypass the construction quote.
        generation.recheck(&p.runtime_source)?;
        Ok(Some((Arc::clone(&model.prepared), session)))
    }
}

#[cfg(test)]
mod tests;
