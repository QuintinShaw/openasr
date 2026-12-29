//! A single capacity-keyed pool owns mutable graphs on all backends. Sealed
//! CPU sessions additionally share the immutable checkpoint and frontend.

use super::*;
use crate::StrongFileIdentity;
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::GgmlDecodeReuseMode;
use crate::models::native_execution_services::selection_evidence_requested;
use crate::models::native_execution_services::session::{
    LoadedModel, SealedModelCache, SealedModelTicket, Session, SessionRequest,
    acquire_sealed_pack_weight_residency,
};
use crate::models::parakeet_runtime_memory::{
    FastConformerMemoryTopology, plan_fastconformer_system_memory,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_memory::{checked_sum, tensor_f32_bytes, tokenizer_btree_quote_bytes};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};

use super::super::graph_config::{canary_decoder_graph_config, canary_encoder_graph_config};
use super::super::runtime_contract::canary_encoder_geometry;

type Binding = LoadedModel<PackWeightResidencyHandle>;
type Key = (
    PackContentKey,
    Option<StrongFileIdentity>,
    ExecutionLaneKey,
    Seq2SeqResidentCapacity,
    GgmlDecodeReuseMode,
    bool,
);
const MAX_SESSIONS: usize = 2;

pub(super) struct Tables {
    pub(super) frontend: CanaryFrontend,
    pub(super) tokenizer: CanaryTokenizer,
}

impl Tables {
    fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, CanaryExecutorError> {
        let reader = build_runtime_tensor_reader_from_preflight(preflight)
            .map_err(|error| CanaryExecutorError::Prepare(error.to_string()))?;
        Ok(Self {
            frontend: CanaryFrontend::new(&reader)?,
            tokenizer: CanaryTokenizer::from_metadata(preflight.metadata())
                .map_err(CanaryExecutorError::Prepare)?,
        })
    }

    fn quote(
        metadata: &GgufMetadata,
        index: &crate::GgufTensorIndex,
    ) -> Result<u64, SystemMemoryOwnerError> {
        checked_sum(
            [
                tokenizer_btree_quote_bytes(metadata, FAMILY)?,
                tensor_f32_bytes(index, "fe.mel_fb", FAMILY)?,
                tensor_f32_bytes(index, "fe.window", FAMILY)?,
            ],
            FAMILY,
            "frontend and tokenizer",
        )
    }

    fn retained_bytes(&self) -> Result<u64, String> {
        self.frontend
            .retained_system_memory_bytes()?
            .checked_add(self.tokenizer.retained_system_memory_bytes()?)
            .ok_or_else(|| "Canary table byte count overflowed".to_string())
    }
}

struct Model {
    binding: Binding,
    tables: Tables,
}

fn capacity(reason: impl Into<String>) -> SystemMemoryOwnerError {
    SystemMemoryOwnerError::capacity_failure("canary-cpu-model", reason)
}

impl HostNeutralPreparedRuntime for Model {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let tables = Tables::quote(context.metadata, context.tensor_index)?;
        let binding =
            Binding::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let bytes = checked_sum([binding, tables], FAMILY, "model")?;
        SystemMemoryAllocationQuote::new(format!("canary-cpu-model:{id}"), bytes, bytes)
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
        .checked_add(self.tables.retained_bytes()?)
        .ok_or_else(|| "Canary model byte count overflowed".to_string())
    }
}

impl Model {
    fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, CanaryExecutorError> {
        let weights =
            acquire_sealed_pack_weight_residency(preflight.runtime_source(), "canary-cpu-model")
                .map_err(CanaryExecutorError::Prepare)?;
        Ok(Self {
            binding: LoadedModel {
                preflight: preflight.clone(),
                weights,
            },
            tables: Tables::load(preflight)?,
        })
    }
}

enum TableOwner {
    Shared(PreparedRuntimeHandle<Model>),
    Direct(Tables),
}

pub(super) struct State {
    pub(super) graphs: CanaryGraphs,
    owner: TableOwner,
}

impl State {
    pub(super) fn parts(&mut self) -> (&mut CanaryGraphs, &Tables) {
        let tables = match &self.owner {
            TableOwner::Shared(model) => &model.tables,
            TableOwner::Direct(tables) => tables,
        };
        (&mut self.graphs, tables)
    }

    fn retained_bytes(&self) -> Result<u64, String> {
        let tables = match &self.owner {
            TableOwner::Shared(_) => 0,
            TableOwner::Direct(tables) => tables.retained_bytes()?,
        };
        self.graphs
            .retained_system_memory_bytes()?
            .checked_add(tables)
            .ok_or_else(|| "Canary session byte count overflowed".to_string())
    }
}

fn session_quote(
    p: &GgufRuntimeSourcePreflight,
    metadata: CanaryExecutionMetadata,
    shared: bool,
) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
    let geometry = canary_encoder_geometry(&metadata);
    let encoder = plan_fastconformer_system_memory(
        p.tensor_index(),
        FastConformerMemoryTopology {
            n_layers: geometry.n_layers,
            hidden_size: geometry.hidden_size,
            checkpoint_has_projection_biases: geometry.bias_present,
            bound_tail_weight: "enc.proj.weight",
            retained_tail_bias: "enc.proj.bias",
        },
    )?;
    let tables = if shared {
        0
    } else {
        Tables::quote(p.metadata(), p.tensor_index())?
    };
    let decoder = CanaryDecoderGraphRuntime::quoted_handle_bytes(metadata.decoder_n_layers)
        .map_err(capacity)?;
    let retained = checked_sum(
        [encoder.graph_retained_bytes, decoder, tables],
        FAMILY,
        "session",
    )?;
    let peak = checked_sum(
        [encoder.build_peak_bytes, decoder, tables],
        FAMILY,
        "session construction",
    )?;
    SystemMemoryAllocationQuote::new(
        format!("canary-session:{}", p.runtime_source().content_id()),
        peak,
        retained,
    )
}

pub(super) struct CpuSessions {
    models: SealedModelCache<Model>,
    sessions: Arc<SessionPool<Key, State>>,
}

impl Default for CpuSessions {
    fn default() -> Self {
        Self {
            models: SealedModelCache::default(),
            sessions: Arc::new(SessionPool::new(
                "openasr-canary-session",
                SessionPoolLimits::new(
                    4,
                    crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
                    MAX_SESSIONS,
                ),
            )),
        }
    }
}

impl CpuSessions {
    pub(super) fn clear(&self) {
        let _fence = self.models.clear();
        self.sessions.clear();
    }

    pub(super) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.sessions
            .evict_where(|(content, ..)| content.pack_content_id == id);
    }

    pub(super) fn checkout(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        metadata: CanaryExecutionMetadata,
        state: Seq2SeqDecoderState,
        offline: bool,
    ) -> Result<Session<Key, State>, CanaryExecutorError> {
        let backend = request.resolved_runtime.backend();
        let p = request.runtime_source_preflight();
        let source = p.runtime_source();
        let ticket: SealedModelTicket = self.models.ticket(source, ()).map_err(cache_error)?;
        let sealed = is_sealed_store_source(source);
        ticket.check().map_err(cache_error)?;
        let shared = sealed
            && backend == GgmlCpuGraphBackend::Cpu
            && !request.request_options.serve_batch.enabled()
            && request.request_options.adapter_path.is_none()
            && !selection_evidence_requested();
        let cpu = (shared && offline).then(|| {
            [
                canary_encoder_graph_config(backend),
                canary_decoder_graph_config(backend),
            ]
        });
        let _demand = cpu.as_ref().map(|_| {
            crate::models::native_execution_services::session::CpuSessionDemand::preparing()
        });
        let model = if shared {
            Some(self.models.get_or_try_insert_with(
                &ticket,
                || request.execution_context.control.is_canceled(),
                PreparedRuntimeQuoteContext {
                    model_architecture: request.selected_family.model_architecture,
                    metadata: p.metadata(),
                    tensor_index: p.tensor_index(),
                    backend,
                },
                || Model::load(p),
                cache_error,
                |e| CanaryExecutorError::Prepare(e.to_string()),
            )?)
        } else {
            None
        };
        let key = (
            PackContentKey::for_runtime_source(source),
            sealed.then(|| source.strong_file_identity()),
            current_execution_lane_key(backend),
            state.resident_capacity(),
            request.resolved_runtime.reuse_mode(),
            shared,
        );
        let pool = Arc::clone(&self.sessions);
        let preflight = model
            .as_ref()
            .map_or(p, |model| &model.binding.preflight)
            .clone();
        let session = self.sessions.checkout_session(
            key.clone(),
            SessionRequest {
                content_id: source.content_id(),
                control: &request.execution_context.control,
                cpu,
                max_sessions: MAX_SESSIONS,
            },
            || {
                ticket.check().map_err(cache_error)?;
                session_quote(p, metadata, shared)
                    .map_err(|err| CanaryExecutorError::Prepare(err.to_string()))
            },
            move || {
                let owner = match model {
                    Some(model) => TableOwner::Shared(model),
                    None => TableOwner::Direct(Tables::load(&preflight)?),
                };
                let graphs = CanaryGraphs::load(&preflight, metadata, state, backend)?;
                if !sealed
                    && (graphs.encoder.retains_source_mapping()
                        || graphs.decoder.retains_source_mapping())
                {
                    // Never return a mutable caller's mapped file to the idle pool.
                    pool.evict_where(|candidate| candidate == &key);
                }
                Ok(State { graphs, owner })
            },
            State::retained_bytes,
            CanaryExecutorError::Actor,
        )?;
        ticket.check().map_err(cache_error)?;
        Ok(session)
    }
}

#[cfg(test)]
#[path = "cpu_session_tests.rs"]
mod tests;
