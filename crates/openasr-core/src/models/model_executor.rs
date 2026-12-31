//! Thread-affine execution and residency for native model stages.

use std::sync::Arc;

use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
};
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SealedModelCache, SealedModelTicket, SessionError, SessionPool,
    SessionPoolLimits, SessionRequest, Stage, allocate_session,
    installed_source_generation_matches, is_sealed_store_source,
};
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteContext,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwner};
use crate::{GgmlPackageFormat, StrongFileIdentity};

/// Family-specific graph construction. Native buffers are admitted by ggml;
/// the decoder quote is for Rust-owned graph and projection memory only.
pub(crate) trait ModelStages: Send + Sync + 'static {
    type ModelData: Send + Sync + 'static;
    type Encoder: 'static;
    type Decoder: 'static;
    type Error: From<SessionError> + Send + 'static;

    /// Narrow the executor's instance limit when this placement duplicates
    /// large device buffers per session.
    fn max_sessions(&self) -> usize {
        usize::MAX
    }
    fn load_model(proof: &GgufRuntimeSourcePreflight) -> Result<Self::ModelData, Self::Error>;
    fn build_encoder(
        &self,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<Self::Encoder, Self::Error>;
    fn build_decoder(
        &self,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<Self::Decoder, Self::Error>;
    fn encoder_quote(
        &self,
        _proof: &GgufRuntimeSourcePreflight,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        SystemMemoryAllocationQuote::new("native encoder", 0, 0).map_err(ownership_error)
    }
    fn encoder_bytes(_encoder: &Self::Encoder) -> Result<u64, String> {
        Ok(0)
    }
    fn decoder_quote(
        &self,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error>;
    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String>;
}

type StagesKey = (
    PackContentKey,
    ExecutionLaneKey,
    StrongFileIdentity,
    ResolvedFamilyRuntimeInput,
    bool,
);

struct StageOwner<S: ModelStages> {
    encoder: Option<SystemMemoryOwner<S::Encoder>>,
    decoder: Option<S::Decoder>,
    // Drop backend handles before the model binding.
    model: PreparedRuntimeHandle<LoadedModel<S::ModelData>>,
}

type StagePool<S> = SessionPool<StagesKey, StageOwner<S>>;

/// One checkout owns both stages on the same native thread. Graphs on the
/// same lane bind the same open model: the native weight cache coalesces them
/// on that thread. Local sources use the same admission and execution, but
/// their workers are never returned to an idle slot.
pub(crate) struct ModelExecutor<S: ModelStages> {
    resident: StagePool<S>,
    transient: StagePool<S>,
    models: SealedModelCache<LoadedModel<S::ModelData>>,
    max_sessions: usize,
}

fn ownership_error<E: From<SessionError>>(reason: impl ToString) -> E {
    SessionError::PoolFailure {
        reason: reason.to_string(),
    }
    .into()
}

impl<S: ModelStages> ModelExecutor<S>
where
    LoadedModel<S::ModelData>: HostNeutralPreparedRuntime,
{
    pub(crate) fn new(name: &'static str, limits: SessionPoolLimits) -> Self {
        Self {
            resident: SessionPool::new(name, limits),
            transient: SessionPool::new(
                name,
                SessionPoolLimits::new(0, 0, limits.max_instances_per_key),
            ),
            models: SealedModelCache::default(),
            max_sessions: limits.max_instances_per_key,
        }
    }

    pub(crate) fn evict(&self, id: &str) {
        let _fence = self.models.evict(id);
        self.resident
            .evict_where(|(key, ..)| key.pack_content_id == id);
        self.transient
            .evict_where(|(key, ..)| key.pack_content_id == id);
    }

    pub(crate) fn clear(&self) {
        let _fence = self.models.clear();
        self.resident.clear();
        self.transient.clear();
    }

    pub(crate) fn execute<I, A: Send + 'static, O: Send + 'static>(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        stages: S,
        cpu: Option<[GgmlCpuGraphConfig; 2]>,
        release_before_decode: bool,
        prepare: impl FnOnce() -> Result<I, S::Error>,
        encode: impl FnOnce(&mut S::Encoder, &S::ModelData, I) -> Result<A, S::Error> + Send + 'static,
        decode: impl FnOnce(&mut S::Decoder, &S::ModelData, A) -> Result<O, S::Error> + Send + 'static,
    ) -> Result<O, S::Error>
    where
        I: Send + 'static,
    {
        let control = &request.execution_context.control;
        let resolved = request.resolved_runtime;
        let proof = request.runtime_source_preflight();
        let source = &proof.runtime_source;
        let check_cancel = || {
            if control.is_canceled() {
                Err(ownership_error("transcription canceled"))
            } else {
                Ok(())
            }
        };
        check_cancel()?;
        let _cancel = crate::ggml_runtime::thread_job_cancel_flag()
            .is_none()
            .then(|| crate::ggml_runtime::InheritedJobCancelGuard::arm(&control.cancel_flag()));
        let demand = cpu.is_some().then(CpuSessionDemand::preparing);
        let input = prepare()?;
        if source.current_strong_file_identity() != Some(source.strong_file_identity()) {
            return Err(ownership_error("pack generation changed since preflight"));
        }
        let ticket = self.models.ticket(source, ()).map_err(ownership_error)?;
        let sealed = || {
            source.package_probe().format == GgmlPackageFormat::GgufCompatible
                && is_sealed_store_source(source)
        };
        let ticket = if sealed() {
            Some(ticket)
        } else if !installed_source_generation_matches(source) {
            return Err(ownership_error(
                "installed pack no longer matches its sealed generation",
            ));
        } else {
            None
        };
        let id = source.content_id();
        let context = PreparedRuntimeQuoteContext {
            model_architecture: request.verified_pack.model_architecture(),
            metadata: &proof.metadata,
            tensor_index: &proof.tensor_index,
            backend: resolved.backend(),
        };
        let load = || -> Result<_, S::Error> {
            Ok(LoadedModel {
                preflight: proof.clone(),
                weights: S::load_model(proof)?,
            })
        };
        let model = if let Some(ticket) = &ticket {
            self.models.get_or_try_insert_with(
                ticket,
                || control.is_canceled(),
                context,
                // Installation authenticated this exact sealed generation. The
                // ticket fences eviction; complete re-verification belongs to verify.
                load,
                ownership_error,
                ownership_error,
            )?
        } else {
            let quote = LoadedModel::<S::ModelData>::system_memory_quote(context, id)
                .map_err(ownership_error)?;
            PreparedRuntimeCache::allocate_once(
                id,
                quote,
                load,
                &|| ownership_error("model allocation panicked"),
                &ownership_error,
                " cache=local",
            )?
        };
        check_cancel()?;
        let check_ticket = || -> Result<(), S::Error> {
            ticket
                .as_ref()
                .map_or(Ok(()), SealedModelTicket::check)
                .map_err(ownership_error)
        };
        let key = (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(resolved.backend()),
            source.strong_file_identity(),
            resolved,
            release_before_decode,
        );
        // The split policy keeps neither graph beyond the view. It can load a
        // smaller decoder only after releasing the encoder's device buffers.
        let pool = if ticket.is_some() && !release_before_decode {
            &self.resident
        } else {
            &self.transient
        };
        let stages = Arc::new(stages);
        let (build_stages, build_model) = (Arc::clone(&stages), Arc::clone(&model));
        let session = pool.checkout_session(
            key,
            SessionRequest {
                content_id: id,
                control,
                cpu,
                max_sessions: self.max_sessions.min(stages.max_sessions()),
            },
            || {
                check_ticket()?;
                if release_before_decode {
                    SystemMemoryAllocationQuote::new("staged model owner", 0, 0)
                        .map_err(ownership_error)
                } else {
                    let proof = &model.preflight;
                    let encoder = stages.encoder_quote(proof)?;
                    let decoder = stages.decoder_quote(proof)?;
                    // Only the retained encoder overlaps decoder construction.
                    let overlap = encoder
                        .retained_bytes
                        .checked_add(decoder.peak_bytes)
                        .ok_or_else(|| ownership_error::<S::Error>("model owner peak overflow"))?;
                    let retained = encoder
                        .retained_bytes
                        .checked_add(decoder.retained_bytes)
                        .ok_or_else(|| {
                            ownership_error::<S::Error>("model owner retention overflow")
                        })?;
                    SystemMemoryAllocationQuote::new(
                        decoder.resource_id,
                        encoder.peak_bytes.max(overlap),
                        retained,
                    )
                    .map_err(ownership_error)
                }
            },
            move || {
                let proof = &build_model.preflight;
                let (encoder, decoder) = if release_before_decode {
                    let encoder = allocate_session(
                        build_stages.encoder_quote(proof)?,
                        || build_stages.build_encoder(proof),
                        S::encoder_bytes,
                        S::Error::from,
                    )?;
                    (encoder, None)
                } else {
                    let encoder = build_stages.build_encoder(proof)?;
                    let decoder = build_stages.build_decoder(proof)?;
                    (
                        SystemMemoryOwner::without_allocation(encoder),
                        Some(decoder),
                    )
                };
                Ok(StageOwner {
                    encoder: Some(encoder),
                    decoder,
                    model: build_model,
                })
            },
            |state| {
                let Some(decoder) = &state.decoder else {
                    // Split stages carry their own leases.
                    return Ok(0);
                };
                let encoder = state.encoder.as_ref().expect("resident encoder");
                S::encoder_bytes(encoder)?
                    .checked_add(S::decoder_bytes(decoder)?)
                    .ok_or_else(|| "model owner retention overflow".into())
            },
            S::Error::from,
        )?;
        drop(demand);
        check_ticket()?;
        // An external replacement need not go through the service's eviction
        // fence. Recheck the named sealed generation after waiting for a lease.
        if ticket.is_some() && !sealed() {
            return Err(ownership_error(
                "installed pack no longer matches its sealed generation",
            ));
        }
        let audio = session
            .run(Stage::Encoder, move |state| {
                let encoder = state.encoder.as_mut().expect("checked-out encoder");
                let encoded = encode(encoder, &state.model.weights, input);
                if release_before_decode {
                    drop(state.encoder.take());
                }
                encoded
            })
            .map_err(S::Error::from)??;
        check_cancel()?;
        session
            .run(Stage::Decoder, move |state| {
                let model = &state.model;
                if let Some(decoder) = &mut state.decoder {
                    return decode(decoder, &model.weights, audio);
                }
                let quote = stages.decoder_quote(&model.preflight)?;
                let mut decoder = allocate_session(
                    quote,
                    || stages.build_decoder(&model.preflight),
                    S::decoder_bytes,
                    S::Error::from,
                )?;
                decode(&mut decoder, &model.weights, audio)
            })
            .map_err(S::Error::from)?
    }
}
