#[cfg(test)]
mod tests;

use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryOwnerError, reserve_host_activation};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, Weak};

// The admitted proof, its mmap residency lease, and immutable BPE tables
// outlive individual graph owners, without retaining any backend handles.
pub(super) struct Model {
    loaded: LoadedModel<PackWeightResidencyHandle>,
    pub(super) tokenizer: MimoAsrTokenizer,
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity = |reason| SystemMemoryOwnerError::capacity_failure("mimo-asr-model", reason);
        let binding_bytes = LoadedModel::<PackWeightResidencyHandle>::binding_bytes(
            context.metadata,
            context.tensor_index,
            content_id,
        )
        .map_err(capacity)?;
        let tokenizer_bytes =
            MimoAsrTokenizer::quoted_retained_system_memory_bytes(context.metadata)
                .map_err(capacity)?;
        let bytes = model_bytes(binding_bytes, tokenizer_bytes).map_err(capacity)?;
        SystemMemoryAllocationQuote::new(format!("mimo-asr-model:{content_id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        model_bytes(
            LoadedModel::<PackWeightResidencyHandle>::binding_bytes(
                &self.loaded.preflight.metadata,
                &self.loaded.preflight.tensor_index,
                self.loaded.preflight.runtime_source.content_id(),
            )?,
            self.tokenizer.retained_system_memory_bytes()?,
        )
    }
}

fn model_bytes(binding: u64, tokenizer: u64) -> Result<u64, String> {
    binding
        .checked_add(tokenizer)
        .ok_or_else(|| "mimo-asr model byte count overflowed".to_string())
}

impl Model {
    fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, MimoAsrExecutorError> {
        let broker = current_native_execution_memory_broker()
            .ok_or_else(|| capacity_error("no injected memory broker"))?;
        let snapshot = DeviceMemorySnapshot {
            free_bytes: crate::host::host_available_memory_bytes()
                .ok_or_else(|| capacity_error("host available memory unavailable"))?,
            total_bytes: crate::host::host_total_memory_bytes()
                .ok_or_else(|| capacity_error("host total memory unavailable"))?,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let mapping = preflight.runtime_source.backing_mmap();
        let cohort = current_memory_reservation_cohort_id();
        let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
            broker.acquire_open_pack_weight_residency(
                MemoryDomainKey::SystemMemory,
                Arc::clone(&mapping),
                snapshot,
                cohort,
            )
        })
        .map_err(capacity_error)?;
        Ok(Self {
            loaded: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            tokenizer: build_tokenizer(preflight)?,
        })
    }
}

fn qualified(source: &crate::GgmlRuntimeSource) -> Option<()> {
    let root = crate::content_store::default_models_root()?;
    (source.trusted_store_content_id().as_deref() == Some(source.content_id())).then_some(())?;
    matches_sealed_generation(&root, source)
}

// The display path can have been replaced since verification. Compare the
// held mapping's generation with the store's own object, never with a second
// open of the caller-controlled path. No bytes from this check feed a graph.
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
        // A replaced object may be a FIFO with no writer. Never wait for
        // one before we can check the type of the opened descriptor.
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

fn configs(request: &GgmlAsrExecutionViewRequest) -> Option<[GgmlCpuGraphConfig; 2]> {
    let runtime = request.resolved_runtime;
    let backend = runtime.backend();
    if backend != GgmlCpuGraphBackend::Cpu
        || request.request_options.serve_batch.enabled()
        || request.request_options.adapter_path.is_some()
        || request.request_options.phrase_bias.is_some()
        || selection_evidence_requested()
    {
        return None;
    }
    let encoder = crate::models::graph_runtime_config::apply_request_execution_placement(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
    );
    let decoder = crate::models::qwen::qwen_decoder_graph_config(backend);
    crate::models::graph_runtime_config::prefer_shared_cpu_owner(
        backend,
        encoder,
        decoder,
        runtime.reuse_mode(),
    )
    .then_some([encoder, decoder])
}

type Key = (
    MimoAsrPreparedRuntimeCacheKey,
    crate::StrongFileIdentity,
    GgmlDecodeReuseMode,
);
pub(super) enum Tokenizer {
    Owned(Box<MimoAsrTokenizer>),
    Shared(PreparedRuntimeHandle<Model>),
}

// Covers the gap before the host cache and session pool acquire their own
// eviction epochs. Never retain a mapping or a graph in this registry.
#[derive(Default)]
struct LoadGate {
    epoch: AtomicU64,
    loading: Mutex<bool>,
    published: Condvar,
}

struct Generation {
    gate: Arc<LoadGate>,
    epoch: u64,
}

struct Loading<'a>(&'a LoadGate);

impl Drop for Loading<'_> {
    fn drop(&mut self) {
        *self
            .0
            .loading
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
        self.0.published.notify_all();
    }
}

impl Generation {
    fn check(&self) -> Result<(), MimoAsrExecutorError> {
        if self.gate.epoch.load(Ordering::Acquire) != self.epoch {
            return Err(capacity_error("model evicted during checkout"));
        }
        Ok(())
    }

    fn checked_qualification(&self, result: Option<()>) -> Result<bool, MimoAsrExecutorError> {
        // Even a miss can race eviction: do not repopulate the fallback pool
        // with the old preflight after the store object was replaced.
        self.check()?;
        Ok(result.is_some())
    }

    fn begin(
        &self,
        control: &crate::TranscriptionControl,
    ) -> Result<Loading<'_>, MimoAsrExecutorError> {
        let poisoned = |_| capacity_error("model load lock poisoned");
        let mut loading = self.gate.loading.lock().map_err(poisoned)?;
        loop {
            self.check()?;
            if control.is_canceled() {
                return Err(capacity_error(
                    "transcription canceled waiting for MiMo model",
                ));
            }
            if !*loading {
                *loading = true;
                return Ok(Loading(&self.gate));
            }
            // Cancellation does not notify this condvar. Match the shared
            // exclusive owner's bounded wait, but never journal this guard.
            loading = self
                .gate
                .published
                .wait_timeout(loading, std::time::Duration::from_millis(25))
                .map_err(|_| capacity_error("model load lock poisoned"))?
                .0;
        }
    }
}

type Generations = HashMap<(String, crate::StrongFileIdentity), Weak<LoadGate>>;

pub(super) struct CpuCache {
    generations: Mutex<Generations>,
    sessions: SessionPool<Key, MimoAsrPreparedRuntime>,
    models: PreparedRuntimeCache<Model>,
}

impl CpuCache {
    pub(super) fn new(limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits) -> Self {
        Self {
            generations: Mutex::default(),
            sessions: SessionPool::new("openasr-mimo-cpu", limits),
            models: PreparedRuntimeCache::default(),
        }
    }
    fn generation(&self, source: &crate::GgmlRuntimeSource) -> Generation {
        let mut entries = self
            .generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        entries.retain(|_, entry| entry.strong_count() != 0);
        let key = (
            source.content_id().to_owned(),
            source.strong_file_identity(),
        );
        let gate = entries
            .get(&key)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                let gate = Arc::new(LoadGate::default());
                entries.insert(key, Arc::downgrade(&gate));
                gate
            });
        Generation {
            epoch: gate.epoch.load(Ordering::Acquire),
            gate,
        }
    }

    pub(super) fn clear(&self) {
        self.invalidate(None);
    }
    pub(super) fn evict(&self, id: &str) {
        self.invalidate(Some(id));
    }
    fn invalidate(&self, id: Option<&str>) {
        let entries = self
            .generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Keep a single cancellable gate even across eviction racing a
        // lookup that has not yet reserved its host-cache slot.
        for ((content, _), entry) in entries.iter() {
            if id.is_none_or(|id| id == content)
                && let Some(gate) = entry.upgrade()
            {
                gate.epoch.fetch_add(1, Ordering::Release);
                gate.published.notify_all();
            }
        }
        if let Some(id) = id {
            self.models.evict_content_id(id);
            self.sessions
                .evict_where(|((content, ..), _, _)| content.pack_content_id == id);
        } else {
            self.models.clear();
            self.sessions.clear();
        }
    }
    fn model(
        &self,
        source: &crate::GgmlRuntimeSource,
        generation: &Generation,
        control: &crate::TranscriptionControl,
        prepare: impl FnOnce() -> Result<PreparedRuntimeHandle<Model>, MimoAsrExecutorError>,
    ) -> Result<PreparedRuntimeHandle<Model>, MimoAsrExecutorError> {
        if let Some(model) = self.models.ready(source) {
            return Ok(model);
        }
        // The host cache's own single-flight wait cannot observe cancellation.
        // Serialize misses for exactly its key; prepare rechecks publication.
        let _load = generation.begin(control)?;
        prepare()
    }

    fn with_qualified_generation<T>(
        &self,
        source: &crate::GgmlRuntimeSource,
        checkout: impl FnOnce(&Generation) -> Result<T, MimoAsrExecutorError>,
    ) -> Result<Option<T>, MimoAsrExecutorError> {
        // Register before inspecting the store so eviction cannot give an
        // already qualified mapping a fresh epoch.
        let generation = self.generation(source);
        if !generation.checked_qualification(qualified(source))? {
            return Ok(None);
        }
        let session = checkout(&generation)?;
        // A queued hot hit skips both cold construction quotes.
        generation.check()?;
        Ok(Some(session))
    }

    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<Session<Key, MimoAsrPreparedRuntime>>, MimoAsrExecutorError> {
        let Some(configs) = configs(request) else {
            return Ok(None);
        };
        self.with_qualified_generation(
            &request.runtime_source_preflight().runtime_source,
            |epoch| self.checkout_qualified(request, configs, epoch),
        )
    }

    fn checkout_qualified(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        configs: [GgmlCpuGraphConfig; 2],
        generation: &Generation,
    ) -> Result<Session<Key, MimoAsrPreparedRuntime>, MimoAsrExecutorError> {
        let _demand = CpuSessionDemand::preparing();
        let proof = request.runtime_source_preflight();
        let source = &proof.runtime_source;
        let backend = request.resolved_runtime.backend();
        let model = self.model(
            source,
            generation,
            &request.execution_context.control,
            || {
                self.models.get_or_try_insert_with(
                    source,
                    PreparedRuntimeQuoteContext {
                        model_architecture: request.selected_family.model_architecture,
                        metadata: &proof.metadata,
                        tensor_index: &proof.tensor_index,
                        backend,
                    },
                    || {
                        generation.check()?;
                        Model::load(proof)
                    },
                    || capacity_error("model cache poisoned"),
                    |e| capacity_error(e.to_string()),
                )
            },
        )?;
        let runtime = request.resolved_runtime;
        let key = (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(backend),
            runtime.native_gqa_capability(),
            runtime.output_plan(),
        );
        let content_id = source.content_id();
        let binding = Arc::clone(&model);
        self.sessions.checkout_session(
            (key, source.strong_file_identity(), runtime.reuse_mode()),
            SessionRequest {
                content_id,
                control: &request.execution_context.control,
                cpu: Some(configs),
                max_sessions: MIMO_ASR_RUNTIME_MAX_INSTANCES_PER_KEY,
            },
            || {
                // The session pool now owns a build slot. A later eviction
                // invalidates its epoch; an earlier one invalidated ours.
                generation.check()?;
                let (peak, retained) = MimoAsrPreparedRuntime::quoted_system_memory_bytes(
                    &model.loaded.preflight,
                    backend,
                    true,
                )?;
                SystemMemoryAllocationQuote::new(
                    format!("mimo-asr-session:{content_id}"),
                    peak,
                    retained,
                )
                .map_err(|e| capacity_error(e.to_string()))
            },
            move || {
                MimoAsrPreparedRuntime::build(
                    &binding.loaded.preflight,
                    runtime,
                    Tokenizer::Shared(Arc::clone(&binding)),
                )
            },
            |r| r.retained_system_memory_bytes().map_err(|e| e.to_string()),
            MimoAsrGgmlExecutor::map_actor_error,
        )
    }
}
