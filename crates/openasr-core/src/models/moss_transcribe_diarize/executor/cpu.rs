use super::*;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::models::native_execution_services::selection_evidence_requested;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SealedModelCache, SealedModelTicket, Session, SessionPool,
    SessionRequest, acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::SystemMemoryOwnerError;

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
    default_prompt_tokens: usize,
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
    let weights = acquire_sealed_pack_weight_residency(&p.runtime_source, "moss-td-cpu-model")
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
    let default_prompt_tokens =
        super::super::decode_prompt::moss_td_fixed_prompt_token_count(&prepared.tokenizer, None)
            .map_err(ownership)?;
    Ok(Model {
        default_prompt_tokens,
        binding: LoadedModel {
            preflight: p.clone(),
            weights,
        },
        // The outer model transaction charges all three immutable components.
        prepared: Arc::new(SystemMemoryOwner::without_allocation(prepared)),
        adaptor,
    })
}

// Eligibility comes from the signed bundled catalog, not from a digest
// embedded in the decoder. The count itself belongs to the admitted model.
fn qualified_digests() -> &'static [String] {
    static DIGESTS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    DIGESTS.get_or_init(|| {
        crate::registry::embedded_model_quants("moss-transcribe-diarize")
            .into_iter()
            .flatten()
            .filter(|pack| matches!(pack.quant.as_str(), "fp16" | "q8_0"))
            .map(|pack| pack.sha256)
            .collect()
    })
}

fn qualified_source(source: &crate::GgmlRuntimeSource) -> bool {
    is_sealed_store_source(source)
        && source
            .content_id()
            .strip_prefix("sha256:")
            .is_some_and(|digest| qualified_digests().iter().any(|id| id == digest))
}

// Permissions and replacement can change without an explicit local eviction.
fn recheck(ticket: &SealedModelTicket, source: &crate::GgmlRuntimeSource) -> Result<(), Error> {
    let sealed = is_sealed_store_source(source);
    ticket.check().map_err(ownership)?;
    sealed
        .then_some(())
        .ok_or_else(|| ownership("sealed CPU model changed during checkout"))
}

pub(super) struct State {
    pub(super) graphs: MossTdUnifiedActorState,
    _model: PreparedRuntimeHandle<Model>,
}

pub(super) struct Cache {
    sessions: SessionPool<Key, State>,
    models: SealedModelCache<Model>,
}

impl Cache {
    pub(super) fn new(limits: SessionPoolLimits) -> Self {
        Self {
            sessions: SessionPool::new("openasr-moss-cpu", limits),
            models: SealedModelCache::default(),
        }
    }

    pub(super) fn default_prompt_tokens(&self, source: &crate::GgmlRuntimeSource) -> Option<usize> {
        let model = self.models.ready(source, ())?;
        is_sealed_store_source(source).then_some(model.default_prompt_tokens)
    }

    pub(super) fn clear(&self) {
        let _fence = self.models.clear();
        self.sessions.clear();
    }
    pub(super) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.sessions
            .evict_where(|(k, ..)| k.content.pack_content_id == id);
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
        {
            return Ok(None);
        }
        let enc = moss_td_encoder_graph_config(backend);
        let dec = moss_td_runtime_graph_config(backend);
        let Some(stages) = SessionRequest::cpu_stages(backend, enc, dec, runtime.reuse_mode())
        else {
            return Ok(None);
        };
        let ticket = self
            .models
            .ticket(&p.runtime_source, ())
            .map_err(ownership)?;
        if !qualified_source(&p.runtime_source) {
            ticket.check().map_err(ownership)?;
            return Ok(None);
        }
        let _demand = CpuSessionDemand::preparing();
        let control = &request.execution_context.control;
        if matches!(
            control.wait_at_slice_boundary(),
            crate::SliceBoundaryControl::Canceled
        ) {
            return Err(ownership("transcription canceled waiting for CPU model"));
        }
        let model = self.models.get_or_try_insert_with(
            &ticket,
            || control.is_canceled(),
            PreparedRuntimeQuoteContext {
                model_architecture: request.selected_family.model_architecture,
                metadata: &p.metadata,
                tensor_index: &p.tensor_index,
                backend,
            },
            || {
                recheck(&ticket, &p.runtime_source)?;
                let model = load(p)?;
                recheck(&ticket, &p.runtime_source)?;
                Ok(model)
            },
            ownership,
            ownership,
        )?;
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
                cpu: Some(stages),
                max_sessions: MOSS_TD_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
            },
            || {
                // The pool has reserved its epoch now. Later evictions will
                // invalidate the checkout even if the build is still running.
                recheck(&ticket, &p.runtime_source)?;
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
        recheck(&ticket, &p.runtime_source)?;
        Ok(Some((Arc::clone(&model.prepared), session)))
    }
}

#[cfg(test)]
mod tests;
