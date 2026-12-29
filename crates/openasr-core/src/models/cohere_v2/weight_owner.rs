//! Resident Cohere v2 GGML weight bindings, pinned to their execution lane.
//!
//! The runner and its loaded-weight context are deliberately the only state
//! that crosses an utterance boundary. Decoder/KV state is request-local in
//! `ggml_executor`, where it is constructed after checkout and dropped before
//! the actor returns to this pool.

use std::sync::Arc;

use super::{ADAPTER_ID, EXECUTOR_ID};
use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgmlCpuGraphRunner, GgmlLoadedWeightContext, GgufRuntimeSourcePreflight,
};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout,
};
use crate::models::ggml_asr_executor::{GgmlAsrExecutionError, OfflineWeightKey};
use crate::models::native_execution_services::ExecutionLaneKey;
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::SystemMemoryOwner;

pub(super) const COHERE_V2_WEIGHT_OWNER_MAX_IDLE_ENTRIES: usize = 2;
// Each owner binds a full pack on the selected device. Slice workers can
// prepare audio concurrently, but must not duplicate the pack on that lane.
pub(super) const COHERE_V2_WEIGHT_OWNER_MAX_INSTANCES_PER_KEY: usize = 1;

type CohereV2WeightOwnerActor = PinnedRuntimeActorCheckout<OfflineWeightKey, CohereV2WeightOwner>;
type CohereV2WeightOwnerActorPool =
    AdmittedPinnedRuntimeActorCheckoutPool<OfflineWeightKey, CohereV2WeightOwner>;

/// Native state that must stay on the thread/lane that created it.
///
/// `GgmlLoadedWeightContext` owns the authentic GGML pack binding and the
/// runner owns its matching backend context. Neither is `Send`; the actor
/// pool consequently moves only request jobs and results across threads.
pub(super) struct CohereV2WeightOwner {
    pub(super) runner: GgmlCpuGraphRunner,
    pub(super) weights: GgmlLoadedWeightContext,
}

#[derive(Clone)]
pub(super) struct CohereV2WeightOwnerPool {
    actors: Arc<CohereV2WeightOwnerActorPool>,
    transient: Arc<CohereV2WeightOwnerActorPool>,
}

impl Default for CohereV2WeightOwnerPool {
    fn default() -> Self {
        Self {
            // Preserve serialized legacy CPU admission, but never return a
            // caller-controlled mapping to an idle slot.
            transient: Arc::new(CohereV2WeightOwnerActorPool::new(
                "openasr-cohere-v2-transient",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    0,
                    0,
                    COHERE_V2_WEIGHT_OWNER_MAX_INSTANCES_PER_KEY,
                ),
            )),
            actors: Arc::new(CohereV2WeightOwnerActorPool::new(
                "openasr-cohere-v2-weight-owner",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    COHERE_V2_WEIGHT_OWNER_MAX_IDLE_ENTRIES,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    COHERE_V2_WEIGHT_OWNER_MAX_INSTANCES_PER_KEY,
                ),
            )),
        }
    }
}

impl CohereV2WeightOwner {
    pub(super) fn config(lane: &ExecutionLaneKey) -> GgmlCpuGraphConfig {
        let mut config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(lane.backend());
        config.set_graph_node_capacity(16_384);
        config
    }

    pub(super) fn load(
        config: GgmlCpuGraphConfig,
        preflight: &GgufRuntimeSourcePreflight,
    ) -> Result<Self, GgmlAsrExecutionError> {
        let graph_error = |error| {
            GgmlAsrExecutionError::from_ggml_cpu_graph_error(EXECUTOR_ID, ADAPTER_ID, error)
        };
        let runner = GgmlCpuGraphRunner::new(config).map_err(graph_error)?;
        let weights = runner
            .load_gguf_weight_context_from_preflight(preflight)
            .map_err(graph_error)?;
        Ok(Self { runner, weights })
    }
}

impl CohereV2WeightOwnerPool {
    pub(super) fn has_idle(&self, key: &OfflineWeightKey) -> bool {
        self.actors.has_idle(key)
    }

    pub(super) fn checkout(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        lane: ExecutionLaneKey,
    ) -> Result<CohereV2WeightOwnerActor, GgmlAsrExecutionError> {
        let key = (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            lane.clone(),
        );
        let build_preflight = preflight.clone();
        let actors = if lane.backend() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu {
            &self.transient
        } else {
            &self.actors
        };
        actors.checkout_or_try_build_with(
            key,
            move || Ok((0, build_preflight)),
            move |preflight| {
                let owner =
                    CohereV2WeightOwner::load(CohereV2WeightOwner::config(&lane), &preflight)?;

                // The loaded context owns the backend's real host import or
                // device copy allocation. The generic actor shell has no
                // separate host payload to charge, and charging it here would
                // double-account that native allocation.
                Ok(SystemMemoryOwner::without_allocation(owner))
            },
            |error| {
                GgmlAsrExecutionError::executor_failed(EXECUTOR_ID, ADAPTER_ID, error.to_string())
            },
        )
    }

    pub(super) fn evict_content_id(&self, pack_content_id: &str) {
        self.actors
            .evict_where(|key| key.0.pack_content_id == pack_content_id);
    }

    pub(super) fn clear(&self) {
        self.actors.clear();
    }
}
