#[cfg(test)]
mod tests;

use super::*;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{GgmlCpuGraphConfig, GgmlDecodeReuseMode, GgufRuntimeSourcePreflight};
use crate::models::native_execution_services::selection_evidence_requested;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, SealedModelCacheError, is_sealed_store_source,
};
use crate::models::native_execution_services::session::{
    LoadedModel, SealedModelCache, SealedModelTicket, SessionRequest,
    acquire_sealed_pack_weight_residency, pool::Session,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::SystemMemoryOwnerError;

fn cache_error(error: SealedModelCacheError) -> MimoAsrExecutorError {
    capacity_error(error.to_string())
}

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
        let weights =
            acquire_sealed_pack_weight_residency(preflight.runtime_source(), "mimo-asr-model")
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

pub(super) struct CpuCache {
    sessions: SessionPool<Key, MimoAsrPreparedRuntime>,
    models: SealedModelCache<Model>,
}

impl CpuCache {
    pub(super) fn new(limits: AdmittedPinnedRuntimeActorCheckoutPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-mimo-cpu", limits),
            models: SealedModelCache::default(),
        }
    }
    pub(super) fn clear(&self) {
        let _fence = self.models.clear();
        self.sessions.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.sessions
            .evict_where(|((content, ..), _, _)| content.pack_content_id == id);
    }

    fn with_qualified_generation<T>(
        &self,
        source: &crate::GgmlRuntimeSource,
        checkout: impl FnOnce(&SealedModelTicket) -> Result<T, MimoAsrExecutorError>,
    ) -> Result<Option<T>, MimoAsrExecutorError> {
        // Register before inspecting the store so eviction cannot give an
        // already qualified mapping a fresh epoch.
        let generation = self.models.ticket(source, ()).map_err(cache_error)?;
        let sealed = is_sealed_store_source(source);
        generation.check().map_err(cache_error)?;
        if !sealed {
            return Ok(None);
        }
        let session = checkout(&generation)?;
        // A queued hot hit skips both cold construction quotes.
        generation.check().map_err(cache_error)?;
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
        generation: &SealedModelTicket,
    ) -> Result<Session<Key, MimoAsrPreparedRuntime>, MimoAsrExecutorError> {
        let _demand = CpuSessionDemand::preparing();
        let proof = request.runtime_source_preflight();
        let source = &proof.runtime_source;
        let backend = request.resolved_runtime.backend();
        let model = self.models.get_or_try_insert_with(
            generation,
            || request.execution_context.control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: &proof.metadata,
                tensor_index: &proof.tensor_index,
                backend,
            },
            || Model::load(proof),
            cache_error,
            |e| capacity_error(e.to_string()),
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
                generation.check().map_err(cache_error)?;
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
