//! Sealed CPU checkout for runtimes with one graph configuration per request.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight,
};
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SealedModelCache, SealedModelCacheError, SealedModelTicket,
    Session, SessionPool, SessionPoolLimits, SessionRequest, acquire_sealed_pack_weight_residency,
    installed_source_generation_matches, is_sealed_store_source,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, current_execution_lane_key, selection_evidence_requested,
};
use crate::models::pack_verifier::VerifiedPack;
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::{GgmlPackageFormat, StrongFileIdentity, TranscriptionControl};

pub(crate) trait CpuSessionLabels: 'static {
    const ARCHITECTURE: &'static str;
    const MODEL: &'static str;
    const RESIDENCY: &'static str;
    const OWNER: &'static str;
}

type Binding = LoadedModel<PackWeightResidencyHandle>;

pub(crate) struct CpuModel<F> {
    binding: Binding,
    family: PhantomData<fn() -> F>,
}

impl<F> CpuModel<F> {
    pub(crate) fn preflight(&self) -> &GgufRuntimeSourcePreflight {
        &self.binding.preflight
    }
}

fn is_sealed_gguf(source: &crate::GgmlRuntimeSource) -> bool {
    source.package_probe().format == GgmlPackageFormat::GgufCompatible
        && is_sealed_store_source(source)
}

impl<F: CpuSessionLabels> CpuModel<F> {
    fn load(proof: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let source = &proof.runtime_source;
        // Installation authenticated the bytes; reject a stale generation
        // rather than rehashing a sealed mapping on cold load.
        if !is_sealed_gguf(source) {
            return Err("installed pack no longer matches its sealed generation".into());
        }
        let weights = acquire_sealed_pack_weight_residency(source, F::RESIDENCY)?;
        Ok(Self {
            binding: LoadedModel {
                preflight: proof.clone(),
                weights,
            },
            family: PhantomData,
        })
    }
}

impl<F: CpuSessionLabels> SystemMemoryMaterialization for CpuModel<F> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = self.preflight();
        Binding::binding_bytes(
            &proof.metadata,
            &proof.tensor_index,
            proof.runtime_source.content_id(),
        )
    }
}

impl<F: CpuSessionLabels> HostNeutralPreparedRuntime for CpuModel<F> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let bytes = Binding::binding_bytes(context.metadata, context.tensor_index, id)
            .map_err(|reason| SystemMemoryOwnerError::capacity_failure(F::MODEL, reason))?;
        SystemMemoryAllocationQuote::new(format!("{}:{id}", F::MODEL), bytes, bytes)
    }
}

type Key = (
    PackContentKey,
    ExecutionLaneKey,
    StrongFileIdentity,
    GgmlDecodeReuseMode,
);

pub(crate) struct CpuState<F, R> {
    pub(crate) runtime: R,
    // Drop the graph before releasing its immutable binding and residency charge.
    _model: PreparedRuntimeHandle<CpuModel<F>>,
    retained: u64,
}

pub(crate) type CpuSession<F, R> = Session<Key, CpuState<F, R>>;

pub(crate) struct SealedCpuCache<F, R> {
    sessions: SessionPool<Key, CpuState<F, R>>,
    models: SealedModelCache<CpuModel<F>>,
    max_sessions: usize,
}

impl<F: CpuSessionLabels, R: 'static> SealedCpuCache<F, R> {
    pub(crate) fn new(limits: SessionPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new(F::OWNER, limits),
            models: SealedModelCache::default(),
            max_sessions: limits.max_instances_per_key,
        }
    }

    pub(crate) fn clear(&self) {
        let _fence = self.models.clear();
        self.sessions.clear();
    }

    pub(crate) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.sessions
            .evict_where(|(key, ..)| key.pack_content_id == id);
    }

    #[cfg(test)]
    pub(crate) fn models(&self) -> &SealedModelCache<CpuModel<F>> {
        &self.models
    }

    pub(crate) fn with_qualified_ticket<T>(
        &self,
        pack: &VerifiedPack,
        control: &TranscriptionControl,
        checkout: impl FnOnce(&SealedModelTicket) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        let source = &pack.preflight().runtime_source;
        let ticket = self.models.ticket(source, ()).map_err(|e| e.to_string())?;
        let qualified = pack.model_architecture() == F::ARCHITECTURE && is_sealed_gguf(source);
        if !qualified && !installed_source_generation_matches(source) {
            return Err("installed pack no longer matches its sealed generation".into());
        }
        let result = ticket.check().map_err(|e| e.to_string()).and_then(|()| {
            if qualified {
                checkout(&ticket).map(Some)
            } else {
                Ok(None)
            }
        });
        // A queued hot checkout skips the cold quote. Fall back locally if
        // eviction invalidated the ticket without canceling the request.
        let checked = ticket.check();
        if qualified && !is_sealed_gguf(source) {
            return Err("installed pack no longer matches its sealed generation".into());
        }
        if checked == Err(SealedModelCacheError::Evicted) && !control.is_canceled() {
            return Ok(None);
        }
        let value = result?;
        checked.map_err(|e| e.to_string())?;
        Ok(value)
    }

    pub(crate) fn model(
        &self,
        proof: &GgufRuntimeSourcePreflight,
        ticket: &SealedModelTicket,
        canceled: impl Fn() -> bool,
    ) -> Result<PreparedRuntimeHandle<CpuModel<F>>, String> {
        self.models.get_or_try_insert_with(
            ticket,
            canceled,
            PreparedRuntimeQuoteContext {
                model_architecture: F::ARCHITECTURE,
                metadata: &proof.metadata,
                tensor_index: &proof.tensor_index,
                backend: GgmlCpuGraphBackend::Cpu,
            },
            || CpuModel::load(proof),
            |e| e.to_string(),
            |e| e.to_string(),
        )
    }

    pub(crate) fn with_checkout_model<T>(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        checkout: impl FnOnce(
            &SealedModelTicket,
            PreparedRuntimeHandle<CpuModel<F>>,
        ) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        if request.resolved_runtime.backend() != GgmlCpuGraphBackend::Cpu
            || selection_evidence_requested()
        {
            return Ok(None);
        }
        let control = &request.execution_context.control;
        if control.is_canceled() {
            return Err("transcription canceled".into());
        }
        let _demand = CpuSessionDemand::preparing();
        self.with_qualified_ticket(&request.verified_pack, control, |ticket| {
            let model = self.model(request.runtime_source_preflight(), ticket, || {
                control.is_canceled()
            })?;
            checkout(ticket, model)
        })
    }

    pub(crate) fn checkout_session(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        ticket: &SealedModelTicket,
        model: &PreparedRuntimeHandle<CpuModel<F>>,
        config: GgmlCpuGraphConfig,
        quote: impl FnOnce() -> Result<SystemMemoryAllocationQuote, String>,
        build: impl FnOnce(&GgufRuntimeSourcePreflight) -> Result<(R, u64), String> + Send + 'static,
    ) -> Result<CpuSession<F, R>, String> {
        let source = &model.preflight().runtime_source;
        let key = (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(request.resolved_runtime.backend()),
            source.strong_file_identity(),
            request.resolved_runtime.reuse_mode(),
        );
        let owner = Arc::clone(model);
        let session = self.sessions.checkout_session(
            key,
            SessionRequest {
                content_id: source.content_id(),
                control: &request.execution_context.control,
                cpu: Some([config; 2]),
                max_sessions: self.max_sessions,
            },
            || {
                ticket.check().map_err(|e| e.to_string())?;
                quote()
            },
            move || {
                let (runtime, retained) = build(owner.preflight())?;
                Ok(CpuState {
                    runtime,
                    _model: owner,
                    retained,
                })
            },
            |state| Ok(state.retained),
            |e| e.to_string(),
        )?;
        ticket.check().map_err(|e| e.to_string())?;
        if !is_sealed_gguf(source) {
            return Err("installed pack no longer matches its sealed generation".into());
        }
        Ok(session)
    }
}
