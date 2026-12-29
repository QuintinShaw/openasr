use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgmlDecodeOutputPlan;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
    selection_evidence_requested,
};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryOwnerError, reserve_host_activation,
};

#[cfg(test)]
mod tests;

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Error = WhisperGgmlExecutorError;
type Key = (
    WhisperUnifiedPersistentSessionKey,
    GgmlDecodeOutputPlan,
    GgmlDecodeReuseMode,
);
pub(super) type Lease = Session<Key, State>;

// One transaction owns both the prepared tokenizer/host views and the proof
// they were built from. The mapping itself has its own broker residency.
pub(super) struct Model {
    pub(super) prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    pub(super) binding: Binding,
}

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("whisper_cpu_model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let prepared = WhisperPreparedRuntime::system_memory_quote(context, id)?;
        let proof =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let total = |bytes: u64| {
            bytes
                .checked_add(proof)
                .ok_or_else(|| capacity("model size overflow"))
        };
        SystemMemoryAllocationQuote::new(
            format!("whisper-cpu-model:{id}"),
            total(prepared.peak_bytes)?,
            total(prepared.retained_bytes)?,
        )
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.binding.preflight;
        Binding::binding_bytes(&p.metadata, &p.tensor_index, p.runtime_source.content_id())?
            .checked_add(self.prepared.retained_system_memory_bytes()?)
            .ok_or_else(|| "Whisper CPU model size overflow".to_string())
    }
}

fn ownership(reason: impl ToString) -> Error {
    Error::RuntimeOwnershipFailed {
        stage: "cpu-model",
        reason: reason.to_string(),
    }
}

fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Model, Error> {
    let broker = current_native_execution_memory_broker()
        .ok_or_else(|| ownership(capacity("no injected memory broker")))?;
    let snapshot = DeviceMemorySnapshot {
        free_bytes: crate::host::host_available_memory_bytes()
            .ok_or_else(|| ownership(capacity("host available memory unavailable")))?,
        total_bytes: crate::host::host_total_memory_bytes()
            .ok_or_else(|| ownership(capacity("host total memory unavailable")))?,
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
    .map_err(ownership)?;
    let prepared = build_whisper_prepared_runtime(preflight)?;
    Ok(Model {
        prepared: Arc::new(SystemMemoryOwner::without_allocation(prepared)),
        binding: LoadedModel {
            preflight: preflight.clone(),
            weights,
        },
    })
}

fn qualified(id: &str, sealed: Option<&str>) -> bool {
    sealed == Some(id)
        && matches!(
            id,
            "sha256:bc3f2c4c1f3e887d8e2e7f614febcdbd2bfe4acd325b104afe2d6c206f3ce60f"
                | "sha256:bf3e42a2e866182077deca694f3f3bc935b3f892a825ad2130b7a0c167014da7"
                | "sha256:13346d7bd47d349ae9e35be5cc8595997be0c2d2a5bbe41b4e3ef1c60a98ca17"
        )
}

// A replaced path can resolve to a sealed object while the held mapping
// still refers to an external file. Check the store's own open handle.
fn matches_sealed_generation(root: &std::path::Path, source: &GgmlRuntimeSource) -> Option<()> {
    let path =
        crate::content_store::object_path(root, source.content_id().strip_prefix("sha256:")?)
            .ok()?;
    let file = std::fs::File::open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || !metadata.permissions().readonly() {
        return None;
    }
    (crate::StrongFileIdentity::of_file(&file, &metadata)? == source.strong_file_identity())
        .then_some(())
}

fn eligible_source(source: &GgmlRuntimeSource) -> bool {
    qualified(
        source.content_id(),
        source.trusted_store_content_id().as_deref(),
    ) && crate::content_store::default_models_root()
        .and_then(|root| matches_sealed_generation(&root, source))
        .is_some()
}

pub(super) struct State {
    pub(super) graphs: WhisperUnifiedRuntimeActorState,
    _model: PreparedRuntimeHandle<Model>,
}

pub(super) struct Cache {
    sessions: SessionPool<Key, State>,
    models: PreparedRuntimeCache<Model>,
}

impl Cache {
    pub(super) fn new(limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-whisper-cpu", limits),
            models: PreparedRuntimeCache::default(),
        }
    }
    pub(super) fn clear(&self) {
        self.sessions.clear();
        self.models.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        self.sessions
            .evict_where(|((key, ..), ..)| key.pack_content_id == id);
        self.models.evict_content_id(id);
    }
    pub(super) fn prepare(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<Option<Pending<'_>>, Error> {
        let runtime = request.resolved_runtime;
        let backend = runtime.backend();
        let options = &request.request_options;
        let p = request.runtime_source_preflight();
        if backend != GgmlCpuGraphBackend::Cpu
            || options.serve_batch.enabled()
            || options.word_timestamps
            || crate::adapter_pack::active_adapter_path(options.adapter_path.as_deref()).is_some()
            || selection_evidence_requested()
            || !eligible_source(&p.runtime_source)
            || super::super::execution_policy::parallel_static_overridden()
            || !crate::models::graph_runtime_config::prefer_shared_cpu_owner(
                backend,
                whisper_encoder_graph_config(backend),
                whisper_decoder_graph_config(backend, WhisperDecoderPlacementPolicy::resolve()),
                runtime.reuse_mode(),
            )
        {
            return Ok(None);
        }
        let demand = CpuSessionDemand::preparing();
        let model = self.models.get_or_try_insert_with(
            &p.runtime_source,
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: &p.metadata,
                tensor_index: &p.tensor_index,
                backend,
            },
            || load(p),
            whisper_runtime_cache_slot_unavailable,
            ownership,
        )?;
        Ok(Some(Pending {
            cache: self,
            model,
            output: runtime.output_plan(),
            _demand: demand,
        }))
    }
}

pub(super) struct Pending<'a> {
    cache: &'a Cache,
    pub(super) model: PreparedRuntimeHandle<Model>,
    output: GgmlDecodeOutputPlan,
    _demand: CpuSessionDemand,
}

impl Pending<'_> {
    pub(super) fn checkout(
        self,
        control: &crate::TranscriptionControl,
        runner: Arc<dyn WhisperEncoderGraphRunner>,
        decoder_state: Seq2SeqDecoderState,
        decoder: GgmlCpuGraphConfig,
        mode: WhisperLoadedF16WeightMode,
        reuse: GgmlDecodeReuseMode,
    ) -> Result<Lease, Error> {
        let source = &self.model.binding.preflight.runtime_source;
        let key = (
            PackContentKey::for_runtime_source(source),
            source.strong_file_identity(),
            current_execution_lane_key(decoder.backend),
            decoder_state.resident_capacity(),
            mode,
        );
        let model = Arc::clone(&self.model);
        let id = source.content_id();
        // The runners admit their native buffers when built. Only the lazy
        // owner shell is allocated here; never recharge the shared model.
        let bytes = size_of::<State>() as u64;
        self.cache.sessions.checkout_session(
            (key, self.output, reuse),
            SessionRequest {
                content_id: id,
                control,
                cpu: Some([whisper_encoder_graph_config(decoder.backend), decoder]),
                max_sessions: WHISPER_ENCODER_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            },
            || {
                SystemMemoryAllocationQuote::new(format!("whisper-cpu-session:{id}"), bytes, bytes)
                    .map_err(ownership)
            },
            move || {
                Ok(State {
                    graphs: WhisperUnifiedRuntimeActorState::new(
                        Arc::clone(&model.prepared),
                        runner,
                    ),
                    _model: model,
                })
            },
            |_| Ok(size_of::<State>() as u64),
            |error| map_whisper_actor_error("cpu-session", error),
        )
    }
}
