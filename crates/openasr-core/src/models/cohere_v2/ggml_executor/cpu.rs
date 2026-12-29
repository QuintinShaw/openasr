use super::super::weight_owner::{
    COHERE_V2_WEIGHT_OWNER_MAX_IDLE_ENTRIES, COHERE_V2_WEIGHT_OWNER_MAX_INSTANCES_PER_KEY as SLOTS,
};
use super::*;
use crate::device::execution_memory::{
    DeviceMemorySnapshot, MemoryDomainKey, MemoryObservationConfidence,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgufRuntimeSourcePreflight;
use crate::models::admitted_pinned_runtime_actor_pool::AdmittedPinnedRuntimeActorCheckoutPoolLimits;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, Session, SessionPool, SessionRequest,
};
use crate::models::native_execution_services::{
    current_memory_reservation_cohort_id, current_native_execution_memory_broker,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryOwnerError, reserve_host_activation,
};
use std::sync::Arc;

#[cfg(test)]
mod tests;

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Key = (OfflineWeightKey, crate::StrongFileIdentity);
struct Model(Binding);

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("cohere_v2_cpu_model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let bytes =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        SystemMemoryAllocationQuote::new(format!("cohere-v2-cpu-model:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for Model {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.0.preflight;
        Binding::binding_bytes(&p.metadata, &p.tensor_index, p.runtime_source.content_id())
    }
}

fn fail(reason: impl ToString) -> GgmlAsrExecutionError {
    GgmlAsrExecutionError::executor_failed(EXECUTOR_ID, ADAPTER_ID, reason.to_string())
}

fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Model, GgmlAsrExecutionError> {
    let broker = current_native_execution_memory_broker()
        .ok_or_else(|| fail(capacity("no injected memory broker")))?;
    let snapshot = DeviceMemorySnapshot {
        free_bytes: crate::host::host_available_memory_bytes()
            .ok_or_else(|| fail(capacity("host available memory unavailable")))?,
        total_bytes: crate::host::host_total_memory_bytes()
            .ok_or_else(|| fail(capacity("host total memory unavailable")))?,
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
    .map_err(fail)?;
    Ok(Model(LoadedModel {
        preflight: preflight.clone(),
        weights,
    }))
}

fn qualified(id: &str, sealed: Option<&str>) -> bool {
    sealed == Some(id)
        && matches!(
            id,
            "sha256:b8949482487afdc729f876f8bbedaed59bbb8e2e9c9847fa8e10964aa3524279"
                | "sha256:4861ecb52e7f2f1f168579e5269c7ee4bf5a01c680dc486c4a3e4de4f21a8e6d"
                | "sha256:35a3ac53bec2da85098ddae21690a57f54d5338cab9162bbc663cf1854a0f9cf"
                | "sha256:91b9bf389b51363e135440d11e8f738644c5ef798c779271a4687a36ff025828"
        )
}

// A caller path could now point at the store while the mapping still holds
// an external file. Compare the held generation to the store object itself.
fn matches_sealed_generation(
    root: &std::path::Path,
    source: &crate::GgmlRuntimeSource,
) -> Option<()> {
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

pub(super) fn eligible(source: &crate::GgmlRuntimeSource) -> bool {
    qualified(
        source.content_id(),
        source.trusted_store_content_id().as_deref(),
    ) && crate::content_store::default_models_root()
        .and_then(|root| matches_sealed_generation(&root, source))
        .is_some()
}

pub(super) struct State {
    pub(super) owner: CohereV2WeightOwner,
    _model: PreparedRuntimeHandle<Model>,
}

pub(super) struct Cache {
    sessions: SessionPool<Key, State>,
    models: PreparedRuntimeCache<Model>,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            sessions: SessionPool::new(
                "openasr-cohere-v2-cpu",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    COHERE_V2_WEIGHT_OWNER_MAX_IDLE_ENTRIES,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    SLOTS,
                ),
            ),
            models: PreparedRuntimeCache::default(),
        }
    }
}

impl Cache {
    pub(super) fn clear(&self) {
        self.sessions.clear();
        self.models.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        self.sessions
            .evict_where(|((key, _), _)| key.pack_content_id == id);
        self.models.evict_content_id(id);
    }
    pub(super) fn checkout(
        self: &Arc<Self>,
        req: &GgmlAsrExecutionViewRequest,
        lane: ExecutionLaneKey,
    ) -> Result<Session<Key, State>, GgmlAsrExecutionError> {
        let _demand = CpuSessionDemand::preparing();
        let p = req.runtime_source_preflight();
        let source = &p.runtime_source;
        let cache = Arc::clone(self);
        let preflight = p.clone();
        let model_architecture = req.selected_family.model_architecture;
        let backend = lane.backend();
        let config = CohereV2WeightOwner::config(&lane);
        let id = source.content_id();
        let key = (PackContentKey::for_runtime_source(source), lane);
        self.sessions.checkout_session(
            (key, source.strong_file_identity()),
            SessionRequest {
                content_id: id,
                control: &req.execution_context.control,
                cpu: Some([config; 2]),
                max_sessions: SLOTS,
            },
            // Charge the resident Rust state, not its separately brokered native
            // allocations. Its reservation spans nested model and graph loads.
            || {
                let bytes = size_of::<State>() as u64;
                SystemMemoryAllocationQuote::new(
                    format!("cohere-v2-cpu-session:{id}"),
                    bytes,
                    bytes,
                )
                .map_err(fail)
            },
            move || {
                // Only a cold, admitted session needs a model handle. Canceled
                // waiters must not pin a new mapping while the slot is busy.
                let model = cache.models.get_or_try_insert_with(
                    &preflight.runtime_source,
                    PreparedRuntimeQuoteContext {
                        model_architecture,
                        metadata: &preflight.metadata,
                        tensor_index: &preflight.tensor_index,
                        backend,
                    },
                    || load(&preflight),
                    || fail("CPU model cache unavailable"),
                    fail,
                )?;
                let owner = CohereV2WeightOwner::load(config, &model.0.preflight)?;
                if owner.weights.resident_host_import_capability().is_none() {
                    return Err(fail("CPU session requires mapped weights"));
                }
                Ok(State {
                    owner,
                    _model: model,
                })
            },
            |state| Ok(size_of_val(state) as u64),
            fail,
        )
    }
}
