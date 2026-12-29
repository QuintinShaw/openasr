use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Duration;

use super::executor::{
    XasrZipformerTranscription, pcm_duration_seconds, transcription_from_decode,
};
use super::graph_config::xasr_zipformer_encoder_graph_config;
use super::greedy::DecodeError;
use super::runtime::{
    XasrCpuWeights, XasrHeadPlan, XasrZipformerPreparedRuntime, xasr_runtime_system_memory_quote,
};
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::admitted_pinned_runtime_actor_pool::AdmittedPinnedRuntimeActorCheckoutPoolLimits;
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionPool, SessionRequest, Stage,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    install_resolved_execution_lane, selection_evidence_requested,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryOwnerError, reserve_host_activation,
};
use crate::{GgmlRuntimeSource, StrongFileIdentity};

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Key = (
    PackContentKey,
    StrongFileIdentity,
    ExecutionLaneKey,
    GgmlDecodeReuseMode,
);
const CPU_SESSIONS: usize = 2;

struct Model {
    binding: Binding,
    weights: XasrCpuWeights,
}

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("xasr-cpu-model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let weights = xasr_runtime_system_memory_quote(
            context.metadata,
            context.tensor_index,
            id,
            XasrHeadPlan::Host,
        )?;
        let binding =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let total = |bytes: u64| {
            binding
                .checked_add(bytes)
                .ok_or_else(|| capacity("model byte count overflowed"))
        };
        SystemMemoryAllocationQuote::new(
            format!("xasr-cpu-model:{id}"),
            total(weights.peak_bytes)?,
            total(weights.retained_bytes)?,
        )
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.binding.preflight;
        Binding::binding_bytes(
            p.metadata(),
            p.tensor_index(),
            p.runtime_source().content_id(),
        )?
        .checked_add(self.weights.retained_system_memory_bytes)
        .ok_or_else(|| "xasr model byte count overflowed".to_string())
    }
}

impl Model {
    fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let broker = current_native_execution_memory_broker().ok_or("no injected memory broker")?;
        let snapshot = DeviceMemorySnapshot {
            free_bytes: crate::host::host_available_memory_bytes()
                .ok_or("host available memory unavailable")?,
            total_bytes: crate::host::host_total_memory_bytes()
                .ok_or("host total memory unavailable")?,
            confidence: MemoryObservationConfidence::DeviceSnapshot,
        };
        let mapping = preflight.runtime_source().backing_mmap();
        let cohort = current_memory_reservation_cohort_id();
        let (weights, _) = reserve_host_activation(snapshot, |snapshot| {
            broker.acquire_open_pack_weight_residency(
                MemoryDomainKey::SystemMemory,
                Arc::clone(&mapping),
                snapshot,
                cohort,
            )
        })?;
        Ok(Self {
            binding: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            weights: XasrCpuWeights::load(preflight)?,
        })
    }
}

// A trusted ID comes from the read-only content store's admission, not the
// stat digest memo. The admitted package has already passed format/shape checks.
pub(super) fn is_sealed(source: &GgmlRuntimeSource) -> bool {
    let Some(id) = source.trusted_store_content_id() else {
        return false;
    };
    id == source.content_id()
        && crate::content_store::default_models_root()
            .is_some_and(|root| matches_sealed_generation(&root, source, &id))
}

fn matches_sealed_generation(root: &Path, source: &GgmlRuntimeSource, id: &str) -> bool {
    // A display path could now point to a different sealed inode. Open only
    // the store's own object and compare with the generation held at preflight.
    let Some(file) = id
        .strip_prefix("sha256:")
        .and_then(|digest| crate::content_store::object_path(root, digest).ok())
        .and_then(|path| std::fs::File::open(path).ok())
    else {
        return false;
    };
    file.metadata().ok().is_some_and(|metadata| {
        metadata.is_file()
            && metadata.permissions().readonly()
            && StrongFileIdentity::of_file(&file, &metadata) == Some(source.strong_file_identity())
    })
}

struct State {
    runtime: XasrZipformerPreparedRuntime,
    _model: PreparedRuntimeHandle<Model>,
}

// Only active requests need an eviction fence. Neither the gate nor the
// registry retains a mapping, an actor or a candidate transaction lease.
type Generation = (String, StrongFileIdentity);

#[derive(Default)]
struct LoadGate {
    epoch: AtomicU64,
    building: Mutex<bool>,
    wake: Condvar,
}

pub(super) struct Snapshot {
    gate: Arc<LoadGate>,
    epoch: u64,
}

struct Building<'a>(&'a LoadGate);

impl Drop for Building<'_> {
    fn drop(&mut self) {
        *self
            .0
            .building
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
        self.0.wake.notify_all();
    }
}

impl Snapshot {
    fn check(&self) -> Result<(), String> {
        if self.epoch != self.gate.epoch.load(Ordering::Acquire) {
            return Err("xasr CPU model evicted during preparation".into());
        }
        Ok(())
    }

    fn acquire(&self, control: &crate::TranscriptionControl) -> Result<Building<'_>, String> {
        let gate = &self.gate;
        let poisoned = || "xasr CPU load gate poisoned".to_string();
        let mut busy = gate.building.lock().map_err(|_| poisoned())?;
        loop {
            if control.is_canceled() {
                return Err(DecodeError::Canceled.to_string());
            }
            self.check()?;
            if !*busy {
                *busy = true;
                return Ok(Building(gate));
            }
            // Cancellation is a flag and does not signal the condition variable.
            busy = gate
                .wake
                .wait_timeout(busy, Duration::from_millis(2))
                .map_err(|_| poisoned())?
                .0;
        }
    }
}

pub(super) struct CpuSessions {
    loads: Mutex<HashMap<Generation, Weak<LoadGate>>>,
    models: PreparedRuntimeCache<Model>,
    sessions: SessionPool<Key, State>,
}

impl std::fmt::Debug for CpuSessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuSessions").finish_non_exhaustive()
    }
}

impl Default for CpuSessions {
    fn default() -> Self {
        Self {
            loads: Mutex::default(),
            models: PreparedRuntimeCache::default(),
            sessions: SessionPool::new(
                "openasr-xasr-cpu-session",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    4,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    CPU_SESSIONS,
                ),
            ),
        }
    }
}

impl CpuSessions {
    pub(super) fn snapshot(&self, source: &GgmlRuntimeSource) -> Snapshot {
        let mut loads = self
            .loads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loads.retain(|_, gate| gate.strong_count() != 0);
        let entry = loads
            .entry((
                source.content_id().to_owned(),
                source.strong_file_identity(),
            ))
            .or_default();
        let gate = entry.upgrade().unwrap_or_else(|| {
            let gate = Arc::new(LoadGate::default());
            *entry = Arc::downgrade(&gate);
            gate
        });
        Snapshot {
            epoch: gate.epoch.load(Ordering::Acquire),
            gate,
        }
    }

    // Serialize new snapshots with both detachments. Existing requests
    // recheck *inside* each cache's reserved slot; after that point the
    // cache's own detach/epoch semantics protect publication.
    pub(super) fn invalidate(&self, id: Option<&str>) {
        let loads = self
            .loads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for ((content, _), weak) in loads.iter() {
            if id.is_none_or(|id| id == content)
                && let Some(gate) = weak.upgrade()
            {
                gate.epoch.fetch_add(1, Ordering::Release);
                gate.wake.notify_all();
            }
        }
        if let Some(id) = id {
            self.sessions
                .evict_where(|(content, ..)| content.pack_content_id == id);
            self.models.evict_content_id(id);
        } else {
            self.sessions.clear();
            self.models.clear();
        }
    }

    pub(super) fn transcribe(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        lane: &ExecutionLaneKey,
        sealed: bool,
        snapshot: Snapshot,
    ) -> Result<Option<XasrZipformerTranscription>, String> {
        let backend = request.resolved_runtime.backend();
        let options = &request.request_options;
        if !sealed
            || backend != GgmlCpuGraphBackend::Cpu
            || options.serve_batch.enabled()
            || options.adapter_path.is_some()
            || options.phrase_bias.is_some()
            || selection_evidence_requested()
            || request.verified_pack.model_architecture()
                != crate::arch::XASR_ZIPFORMER_GGML_ARCHITECTURE_ID
        {
            return Ok(None);
        }
        if lane.backend() != backend {
            return Err("xasr runtime lane disagrees with the resolved backend".to_string());
        }
        let _lane = install_resolved_execution_lane(lane.clone());
        let config = xasr_zipformer_encoder_graph_config(backend);
        if config.backend != backend {
            return Err(
                "xasr graph configuration changed the candidate-resolved backend".to_string(),
            );
        }
        let demand = CpuSessionDemand::preparing();
        let context = Arc::clone(&request.execution_context);
        if context.is_canceled() {
            return Err("xasr transcription canceled".to_string());
        }
        let samples = &request.prepared_audio.samples_f32;
        let duration = pcm_duration_seconds(samples);
        let features = XasrZipformerPreparedRuntime::prepare_features(samples)?;
        if context.is_canceled() {
            return Err("xasr transcription canceled".to_string());
        }
        let p = request.runtime_source_preflight();
        let source = p.runtime_source();
        let id = source.content_id();
        let model = if let Some(ready) = self.models.ready(source) {
            ready
        } else {
            #[cfg(test)]
            tests::after_miss();
            let _building = snapshot.acquire(&context.control)?;
            self.models.get_or_try_insert_with(
                source,
                PreparedRuntimeQuoteContext {
                    model_architecture: request.selected_family.model_architecture,
                    metadata: p.metadata(),
                    tensor_index: p.tensor_index(),
                    backend,
                },
                || {
                    snapshot.check()?;
                    Model::load(p)
                },
                || "xasr CPU model cache poisoned".to_string(),
                |e| e.to_string(),
            )?
        };
        snapshot.check()?;
        let bytes = size_of::<State>() as u64;
        #[cfg(test)]
        let fault = tests::before_checkout();
        let lease = self.sessions.checkout_session(
            (
                PackContentKey::for_runtime_source(source),
                source.strong_file_identity(),
                lane.clone(),
                request.resolved_runtime.reuse_mode(),
            ),
            SessionRequest {
                content_id: id,
                control: &context.control,
                cpu: Some([config; 2]),
                max_sessions: CPU_SESSIONS,
            },
            || {
                snapshot.check()?;
                SystemMemoryAllocationQuote::new(format!("xasr-cpu-session:{id}"), bytes, bytes)
                    .map_err(|e| e.to_string())
            },
            move || {
                let runtime =
                    XasrZipformerPreparedRuntime::from_cpu_weights(&model.weights, config)?;
                Ok(State {
                    runtime,
                    _model: model,
                })
            },
            |_| Ok(size_of::<State>() as u64),
            |e| e.to_string(),
        )?;
        drop(demand);
        let timestamps = options.word_timestamps;
        // The CPU host head alternates with the encoder once per hop; it
        // performs no GGML work and uses the same permit for the whole job.
        lease
            .run(Stage::Encoder, move |state| {
                #[cfg(test)]
                let (features, _abort) = fault.apply(features);
                let runtime = &mut state.runtime;
                let decoded = runtime
                    .transcribe_features(
                        &features,
                        &|| context.is_canceled(),
                        context.decode_work_progress_observer(),
                    )
                    .map_err(|e| e.to_string())?;
                if context.is_canceled() {
                    return Err(DecodeError::Canceled.to_string());
                }
                transcription_from_decode(runtime, decoded, timestamps, duration)
            })
            .map_err(|e| e.to_string())?
            .map(Some)
    }
}

#[cfg(test)]
#[path = "cpu_session_tests.rs"]
mod tests;
