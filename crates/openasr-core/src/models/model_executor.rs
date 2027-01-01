//! Thread-affine execution and residency for native model stages.

use std::{path::PathBuf, sync::Arc};

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlDecodeReuseMode, GgmlNativeGqaCapability,
    GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput, thread_job_cancel_flag,
    thread_job_cancel_requested,
};
use crate::models::ggml_asr_executor::GgmlAsrExecutionViewRequest;
use crate::models::native_execution_services::session::{
    CpuPermitScope, CpuSessionDemand, LoadedModel, SealedModelCache, Session, SessionError,
    SessionPool, SessionPoolLimits, SessionRequest, Stage, acquire_pack_weight_residency,
    allocate_session, installed_source_generation_matches, is_sealed_store_source,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, current_execution_lane, current_execution_lane_key,
};
use crate::models::pack_verifier::VerifiedPack;
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeHandle, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_memory::{cpu_quote_context, pool_quote};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryOwner, SystemMemoryOwnerError,
};
use crate::{GgmlPackageFormat, GgmlRuntimeSource, StrongFileIdentity, TranscriptionControl};

/// Family-specific graph construction. Native buffers are admitted by ggml;
/// the decoder quote is for Rust-owned graph and projection memory only.
pub(crate) trait ModelStages: Send + Sync + 'static {
    type ModelData: Send + Sync + 'static;
    type Encoder: 'static;
    type Decoder: 'static;
    type Error: From<SessionError> + Send + 'static;

    /// Set for models that run many short graphs per request. Cancellation is
    /// then observed between device graphs instead of at every dispatch.
    const CANCEL_BETWEEN_DEVICE_GRAPHS: bool = false;

    /// Narrow the executor's instance limit when this placement duplicates
    /// large device buffers per session.
    fn max_sessions(&self) -> usize {
        usize::MAX
    }
    /// Set when one decoder can switch its output (compact token or full
    /// logits) between requests. The executor applies it before each decode,
    /// and such requests share a session instead of loading the weights twice.
    fn output_selector() -> Option<fn(&mut Self::Decoder, ResolvedFamilyRuntimeInput)> {
        None
    }
    /// Family-local graph layout not represented by the generic decode plan
    /// (for example a trace-capable transducer joiner versus a host head).
    fn graph_variant(&self) -> u8 {
        0
    }
    /// Preserve stage threading for specialized graph routes. This never
    /// controls whether the file acquires a permit.
    fn file_cpu_team(&self, _request: &GgmlAsrExecutionViewRequest<'_>) -> FileCpuTeam {
        FileCpuTeam::Default
    }
    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error>;
    /// Models that differ by placement must not share an incompatible cache entry.
    fn model_variant(_backend: GgmlCpuGraphBackend) -> bool {
        false
    }
    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error>;
    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Decoder, Self::Error>;
    fn encoder_quote(
        &self,
        _model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        SystemMemoryAllocationQuote::new("native encoder", 0, 0).map_err(ownership_error)
    }
    fn encoder_bytes(_encoder: &Self::Encoder) -> Result<u64, String> {
        Ok(0)
    }
    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error>;
    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String>;
}

pub(crate) enum FileCpuTeam {
    Default,
    Shared,
    Configured,
}

pub(crate) enum ViewCpu {
    File([GgmlCpuGraphConfig; 2]),
    Live(Option<[GgmlCpuGraphConfig; 2]>),
}

impl From<[GgmlCpuGraphConfig; 2]> for ViewCpu {
    fn from(configs: [GgmlCpuGraphConfig; 2]) -> Self {
        Self::File(configs)
    }
}

pub(super) type StagesKey = (
    PackContentKey,
    ExecutionLaneKey,
    StrongFileIdentity,
    Option<PathBuf>,
    GraphIdentity,
    u8,
    bool,
);

/// Everything in the resolved plan that a built session depends on. The
/// backend is part of the lane key.
type GraphIdentity = (
    GgmlNativeGqaCapability,
    GgmlDecodeReuseMode,
    Option<ResolvedFamilyRuntimeInput>,
);

fn graph_identity(resolved: ResolvedFamilyRuntimeInput, selects_output: bool) -> GraphIdentity {
    (
        resolved.native_gqa_capability(),
        resolved.reuse_mode(),
        (!selects_output).then_some(resolved),
    )
}

/// Immutable binding for a runtime whose parsed tensors live on its owner.
/// Sealed pack residency remains charged even if its last graph is evicted.
#[derive(Debug, Clone)]
pub(crate) struct SourceBinding {
    _residency: Option<crate::device::pack_weight_residency::PackWeightResidencyHandle>,
}

impl SourceBinding {
    pub(crate) fn load(
        proof: &GgufRuntimeSourcePreflight,
        stage: &'static str,
    ) -> Result<Self, String> {
        let source = proof.runtime_source();
        is_sealed_store_source(source)
            .then(|| acquire_pack_weight_residency(source, stage))
            .transpose()
            .map(|_residency| Self { _residency })
    }
}

impl HostNeutralPreparedRuntime for LoadedModel<SourceBinding> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let bytes = Self::binding_bytes(context.metadata, context.tensor_index, id)
            .map_err(|reason| SystemMemoryOwnerError::capacity_failure("model binding", reason))?;
        SystemMemoryAllocationQuote::new(format!("model-binding:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for LoadedModel<SourceBinding> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let p = &self.preflight;
        Self::binding_bytes(
            p.metadata(),
            p.tensor_index(),
            p.runtime_source().content_id(),
        )
    }
}

struct StageOwner<S: ModelStages> {
    encoder: Option<SystemMemoryOwner<S::Encoder>>,
    decoder: Option<S::Decoder>,
    // Drop backend handles before the model binding.
    model: PreparedRuntimeHandle<LoadedModel<S::ModelData>>,
}

type StagePool<S> = SessionPool<StagesKey, StageOwner<S>>;
type ModelVariant = (bool, Option<PathBuf>);

pub(crate) struct ModelSession<S: ModelStages> {
    session: Session<StagesKey, StageOwner<S>>,
    stages: Arc<S>,
    resolved: ResolvedFamilyRuntimeInput,
    release_before_decode: bool,
    control: Arc<TranscriptionControl>,
    // A long-lived borrow keeps using the verified, open generation even if
    // its name is removed or replaced. Never publish that stale actor idle.
    sealed_binding: Option<PreparedRuntimeHandle<LoadedModel<S::ModelData>>>,
}

impl<S: ModelStages> Drop for ModelSession<S> {
    fn drop(&mut self) {
        if self
            .sealed_binding
            .as_ref()
            .is_some_and(|model| !is_sealed_store_source(&model.preflight.runtime_source))
        {
            self.session.discard_on_return();
        }
    }
}

/// One checkout owns both stages on the same native thread. Graphs on the
/// same lane bind the same open model: the native weight cache coalesces them
/// on that thread. Sealed objects and direct paths use the same admission
/// and pools, with separate cache keys even when they name the same inode.
pub(crate) struct ModelExecutor<S: ModelStages> {
    resident: StagePool<S>,
    transient: StagePool<S>,
    models: SealedModelCache<LoadedModel<S::ModelData>, ModelVariant>,
    max_sessions: usize,
}

fn ownership_error<E: From<SessionError>>(reason: impl ToString) -> E {
    SessionError::PoolFailure {
        reason: reason.to_string(),
    }
    .into()
}

fn local_generation_matches(source: &GgmlRuntimeSource) -> bool {
    let expected = Some(source.strong_file_identity());
    // fstat alone cannot see unlink or replacement of a still-open file.
    source.current_strong_file_identity() == expected
        && StrongFileIdentity::read_model_pack(source.path()).map(|(identity, _)| identity)
            == expected
}

fn check_cancel<E: From<SessionError>>(control: &TranscriptionControl) -> Result<(), E> {
    if control.is_canceled() || thread_job_cancel_requested() {
        Err(ownership_error("transcription canceled"))
    } else {
        Ok(())
    }
}

fn arm_cancel(
    control: &TranscriptionControl,
) -> Option<crate::ggml_runtime::InheritedJobCancelGuard> {
    thread_job_cancel_flag()
        .is_none()
        .then(|| crate::ggml_runtime::InheritedJobCancelGuard::arm(&control.cancel_flag()))
}

fn cancel_scope<S: ModelStages>() -> Option<crate::ggml_runtime::CancelBetweenDeviceGraphs> {
    S::CANCEL_BETWEEN_DEVICE_GRAPHS.then(crate::ggml_runtime::CancelBetweenDeviceGraphs::install)
}

impl<S: ModelStages> ModelExecutor<S>
where
    LoadedModel<S::ModelData>: HostNeutralPreparedRuntime,
{
    pub(crate) fn new(name: &'static str, limits: SessionPoolLimits) -> Self {
        let resident = StagePool::<S>::new(name, limits);
        let sessions = resident.clone();
        let models = SealedModelCache::with_lru_retirement(move |(id, file, (variant, path))| {
            sessions.evict_where(|(content, lane, identity, local_path, ..)| {
                content.pack_content_id == id.as_ref()
                    && identity == file
                    && local_path == path
                    && S::model_variant(lane.backend()) == *variant
            });
        });
        Self {
            resident,
            transient: SessionPool::new(
                name,
                SessionPoolLimits::new(0, 0, limits.max_instances_per_key),
            ),
            models,
            max_sessions: limits.max_instances_per_key,
        }
    }

    /// Non-building probe for planning that needs an already-admitted model.
    pub(crate) fn ready_model(
        &self,
        proof: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Option<PreparedRuntimeHandle<LoadedModel<S::ModelData>>> {
        let source = proof.runtime_source();
        if source.package_probe().format != GgmlPackageFormat::GgufCompatible
            || !is_sealed_store_source(source)
        {
            return None;
        }
        self.models.ready(source, (S::model_variant(backend), None))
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
        cpu: impl Into<ViewCpu>,
        release_before_decode: bool,
        prepare: impl FnOnce() -> Result<I, S::Error>,
        encode: impl FnOnce(&mut S::Encoder, &S::ModelData, I) -> Result<A, S::Error> + Send + 'static,
        decode: impl FnOnce(&mut S::Decoder, &S::ModelData, A) -> Result<O, S::Error> + Send + 'static,
    ) -> Result<O, S::Error>
    where
        I: Send + 'static,
    {
        self.execute_job(
            request,
            stages,
            cpu.into(),
            release_before_decode,
            || {
                let input = prepare()?;
                Ok(|_: &S::ModelData, _: &mut S| Ok(input))
            },
            encode,
            decode,
        )
    }

    /// Prepare on the caller using the same admitted model as the graph stages.
    /// Set any model-dependent stage policy before computing the session key.
    pub(crate) fn execute_with_model<I, A: Send + 'static, O: Send + 'static>(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        stages: S,
        configs: [GgmlCpuGraphConfig; 2],
        prepare: impl FnOnce(&S::ModelData, &mut S) -> Result<I, S::Error>,
        encode: impl FnOnce(&mut S::Encoder, &S::ModelData, I) -> Result<A, S::Error> + Send + 'static,
        decode: impl FnOnce(&mut S::Decoder, &S::ModelData, A) -> Result<O, S::Error> + Send + 'static,
    ) -> Result<O, S::Error>
    where
        I: Send + 'static,
    {
        self.execute_job(
            request,
            stages,
            ViewCpu::File(configs),
            false,
            || Ok(prepare),
            encode,
            decode,
        )
    }

    fn execute_job<I, A: Send + 'static, O: Send + 'static, P>(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        stages: S,
        cpu: ViewCpu,
        release_before_decode: bool,
        prepare: impl FnOnce() -> Result<P, S::Error>,
        encode: impl FnOnce(&mut S::Encoder, &S::ModelData, I) -> Result<A, S::Error> + Send + 'static,
        decode: impl FnOnce(&mut S::Decoder, &S::ModelData, A) -> Result<O, S::Error> + Send + 'static,
    ) -> Result<O, S::Error>
    where
        I: Send + 'static,
        P: FnOnce(&S::ModelData, &mut S) -> Result<I, S::Error>,
    {
        let resolved = request.resolved_runtime;
        let cpu_lane = resolved.backend() == GgmlCpuGraphBackend::Cpu;
        let (cpu, scope) = match cpu {
            ViewCpu::Live(cpu) => (cpu, CpuPermitScope::Session { cpu_lane }),
            ViewCpu::File(configs) => {
                let configured_threads = match stages.file_cpu_team(request) {
                    FileCpuTeam::Default => {
                        release_before_decode
                            || !SessionRequest::default_cpu_team(
                                resolved.backend(),
                                configs,
                                resolved.reuse_mode(),
                            )
                    }
                    FileCpuTeam::Shared => false,
                    FileCpuTeam::Configured => true,
                };
                (
                    SessionRequest::cpu_file_stages(resolved.backend(), configs),
                    CpuPermitScope::File {
                        cpu_lane,
                        configured_threads,
                    },
                )
            }
        };
        let (session, input) =
            self.prepare_view(request, stages, cpu, scope, release_before_decode, prepare)?;
        session.run(input, encode, decode)
    }

    /// Pin one owner across calls. CPU admission is for cold build and each
    /// submitted job, not the lifetime of the checkout. The caller installs
    /// the same resolved lane and its job context on every submission.
    pub(crate) fn checkout(
        &self,
        pack: &VerifiedPack,
        resolved: ResolvedFamilyRuntimeInput,
        stages: S,
        cpu: Option<[GgmlCpuGraphConfig; 2]>,
        control: Arc<TranscriptionControl>,
    ) -> Result<ModelSession<S>, S::Error> {
        check_cancel::<S::Error>(&control)?;
        if current_execution_lane().is_some_and(|lane| lane.backend() != resolved.backend()) {
            return Err(ownership_error(
                "runtime lane disagrees with resolved backend",
            ));
        }
        self.checkout_with_scope(
            pack,
            resolved,
            stages,
            cpu,
            CpuPermitScope::Operation {
                cpu_lane: resolved.backend() == GgmlCpuGraphBackend::Cpu,
            },
            false,
            control,
            |_, _| Ok(()),
        )
        .map(|(session, ())| session)
    }

    /// A file using one combined runtime keeps its batch CPU permit for the job.
    pub(crate) fn checkout_file<I>(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        stages: S,
        graph_configs: [GgmlCpuGraphConfig; 2],
        prepare: impl FnOnce() -> Result<I, S::Error>,
    ) -> Result<(ModelSession<S>, I), S::Error> {
        let cpu =
            SessionRequest::cpu_file_stages(request.resolved_runtime.backend(), graph_configs);
        let scope = CpuPermitScope::File {
            cpu_lane: request.resolved_runtime.backend() == GgmlCpuGraphBackend::Cpu,
            configured_threads: false,
        };
        self.prepare_view(request, stages, cpu, scope, false, || {
            let input = prepare()?;
            Ok(|_: &S::ModelData, _: &mut S| Ok(input))
        })
    }

    fn prepare_view<I, P>(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
        stages: S,
        cpu: Option<[GgmlCpuGraphConfig; 2]>,
        scope: CpuPermitScope,
        release_before_decode: bool,
        prepare: impl FnOnce() -> Result<P, S::Error>,
    ) -> Result<(ModelSession<S>, I), S::Error>
    where
        P: FnOnce(&S::ModelData, &mut S) -> Result<I, S::Error>,
    {
        let control = &request.execution_context.control;
        check_cancel::<S::Error>(control)?;
        let _cancel = arm_cancel(control);
        let _demand = cpu.is_some().then(CpuSessionDemand::preparing);
        self.checkout_with_scope(
            &request.verified_pack,
            request.resolved_runtime,
            stages,
            cpu,
            scope,
            release_before_decode,
            Arc::clone(control),
            prepare()?,
        )
    }

    pub(super) fn session_key(
        proof: &GgufRuntimeSourcePreflight,
        resolved: ResolvedFamilyRuntimeInput,
        stages: &S,
        release_before_decode: bool,
        local_path: Option<PathBuf>,
    ) -> StagesKey {
        let source = proof.runtime_source();
        (
            PackContentKey::for_runtime_source(source),
            current_execution_lane_key(resolved.backend()),
            source.strong_file_identity(),
            local_path,
            graph_identity(resolved, S::output_selector().is_some()),
            stages.graph_variant(),
            release_before_decode,
        )
    }

    fn checkout_with_scope<I>(
        &self,
        pack: &VerifiedPack,
        resolved: ResolvedFamilyRuntimeInput,
        mut stages: S,
        cpu: Option<[GgmlCpuGraphConfig; 2]>,
        scope: CpuPermitScope,
        release_before_decode: bool,
        control: Arc<TranscriptionControl>,
        prepare: impl FnOnce(&S::ModelData, &mut S) -> Result<I, S::Error>,
    ) -> Result<(ModelSession<S>, I), S::Error> {
        let _cancel = arm_cancel(&control);
        let proof = pack.preflight();
        let source = &proof.runtime_source;
        if source.current_strong_file_identity() != Some(source.strong_file_identity()) {
            return Err(ownership_error("pack generation changed since preflight"));
        }
        let backend = resolved.backend();
        let variant = S::model_variant(backend);
        let ticket = self
            .models
            .ticket(source, (variant, None))
            .map_err(ownership_error)?;
        let sealed = || {
            source.package_probe().format == GgmlPackageFormat::GgufCompatible
                && is_sealed_store_source(source)
        };
        let is_sealed = sealed();
        if !is_sealed && !installed_source_generation_matches(source) {
            return Err(ownership_error(
                "installed pack no longer matches its sealed generation",
            ));
        }
        let local_path = (!is_sealed).then(|| source.path().to_owned());
        let ticket = ticket.with_extra_key((variant, local_path.clone()));
        let check_local = || -> Result<(), S::Error> {
            if !is_sealed && !local_generation_matches(source) {
                return Err(ownership_error("pack generation changed since preflight"));
            }
            Ok(())
        };
        check_local()?;
        if let Some(path) = &local_path {
            // A replacement at this path should not keep the previous model
            // charged until the LRU fills. Different paths and sealed entries
            // still follow normal LRU and explicit content-wide eviction.
            let changed = |file: &StrongFileIdentity, local_path: &Option<PathBuf>| {
                local_path.as_ref() == Some(path) && *file != source.strong_file_identity()
            };
            self.models
                .retire_where(|(_, file, (_, origin))| changed(file, origin));
            self.resident
                .evict_where(|(_, _, file, origin, ..)| changed(file, origin));
        }
        let id = source.content_id();
        let context = if resolved.backend() == GgmlCpuGraphBackend::Cpu {
            cpu_quote_context(proof)
        } else {
            PreparedRuntimeQuoteContext {
                metadata: &proof.metadata,
                tensor_index: &proof.tensor_index,
                backend,
            }
        };
        let model = self.models.get_or_try_insert_with(
            &ticket,
            || control.is_canceled() || thread_job_cancel_requested(),
            context,
            || -> Result<_, S::Error> {
                check_local()?;
                // Family bindings already admit sealed mappings where needed.
                // Retained local models must keep a charge even without a graph.
                let local_residency = (!is_sealed)
                    .then(|| acquire_pack_weight_residency(source, "local model binding"))
                    .transpose()
                    .map_err(ownership_error)?;
                let weights = S::load_model(proof, backend)?;
                check_local()?;
                Ok(LoadedModel {
                    preflight: proof.clone(),
                    weights,
                    _local_residency: local_residency,
                })
            },
            ownership_error,
            ownership_error,
        )?;
        check_cancel::<S::Error>(&control)?;
        let check_ticket = || -> Result<(), S::Error> { ticket.check().map_err(ownership_error) };
        check_ticket()?;
        check_local()?;
        let input = prepare(&model.weights, &mut stages)?;
        check_cancel::<S::Error>(&control)?;
        let key = Self::session_key(proof, resolved, &stages, release_before_decode, local_path);
        // A nonretained model (or one evicted during preparation) must not
        // borrow/publish a resident actor. Pin only through checkout; after
        // that, LRU invalidates the pool generation even for a busy lease.
        // Split graphs always use the transient pool.
        let pin = (!release_before_decode)
            .then(|| self.models.pin_current(&ticket, &model))
            .flatten();
        let publish_if = (!is_sealed && pin.is_some()).then(|| {
            let source = source.clone();
            Box::new(move || local_generation_matches(&source))
                as Box<dyn FnOnce() -> bool + Send + Sync>
        });
        let pool = if pin.is_some() {
            &self.resident
        } else {
            &self.transient
        };
        let stages = Arc::new(stages);
        let (build_stages, build_model) = (Arc::clone(&stages), Arc::clone(&model));
        let long_lived = matches!(scope, CpuPermitScope::Operation { .. });
        let session = pool.checkout_session_scoped(
            key,
            SessionRequest {
                content_id: id,
                control: &control,
                cpu,
                max_sessions: self.max_sessions.min(stages.max_sessions()),
            },
            scope,
            check_ticket,
            publish_if,
            || {
                check_ticket()?;
                check_local()?;
                if release_before_decode {
                    SystemMemoryAllocationQuote::new("staged model owner", 0, 0)
                        .map_err(ownership_error)
                } else {
                    let encoder = stages.encoder_quote(&model)?;
                    let decoder = stages.decoder_quote(&model)?;
                    if decoder.peak_bytes == 0 {
                        // A unit decoder has no allocation to add or name.
                        return Ok(encoder);
                    }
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
                    pool_quote(
                        decoder.resource_id,
                        (encoder.peak_bytes.max(overlap), retained),
                    )
                    .map(|(_, quote)| quote)
                    .map_err(ownership_error)
                }
            },
            move || {
                let (encoder, decoder) = if release_before_decode {
                    let encoder = allocate_session(
                        build_stages.encoder_quote(&build_model)?,
                        || build_stages.build_encoder(&build_model),
                        S::encoder_bytes,
                        S::Error::from,
                    )?;
                    (encoder, None)
                } else {
                    let encoder = build_stages.build_encoder(&build_model)?;
                    let decoder = build_stages.build_decoder(&build_model)?;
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
        drop(pin);
        let mut session = ModelSession {
            session,
            stages,
            resolved,
            release_before_decode,
            control,
            sealed_binding: (long_lived && is_sealed).then_some(model),
        };
        if let Err(error) = check_ticket() {
            session.session.discard_on_return();
            return Err(error);
        }
        // An external replacement need not go through the service's eviction
        // fence. Recheck the named generation after waiting for a lease.
        if is_sealed && !sealed() {
            session.session.discard_on_return();
            return Err(ownership_error(
                "installed pack no longer matches its sealed generation",
            ));
        }
        if let Err(error) = check_local() {
            session.session.discard_on_return();
            return Err(error);
        }
        Ok((session, input))
    }
}

impl<S: ModelStages> ModelSession<S> {
    /// Run a complete job on a combined runtime, or an encoder-only job,
    /// without dispatching a placeholder decoder operation.
    pub(crate) fn run_encoder<O: Send + 'static>(
        &self,
        op: impl FnOnce(&mut S::Encoder, &S::ModelData) -> Result<O, S::Error> + Send + 'static,
    ) -> Result<O, S::Error> {
        let _cancel = arm_cancel(&self.control);
        check_cancel::<S::Error>(&self.control)?;
        let release_before_decode = self.release_before_decode;
        self.session
            .run(Stage::Encoder, move |state| {
                let _cancel = cancel_scope::<S>();
                let encoder = state.encoder.as_mut().expect("checked-out encoder");
                let result = op(encoder, &state.model.weights);
                if release_before_decode {
                    drop(state.encoder.take());
                }
                result
            })
            .map_err(S::Error::from)?
    }

    pub(crate) fn run<I: Send + 'static, A: Send + 'static, O: Send + 'static>(
        &self,
        input: I,
        encode: impl FnOnce(&mut S::Encoder, &S::ModelData, I) -> Result<A, S::Error> + Send + 'static,
        decode: impl FnOnce(&mut S::Decoder, &S::ModelData, A) -> Result<O, S::Error> + Send + 'static,
    ) -> Result<O, S::Error> {
        let _cancel = arm_cancel(&self.control);
        let audio = self.run_encoder(move |encoder, model| encode(encoder, model, input))?;
        check_cancel::<S::Error>(&self.control)?;
        let (resolved, stages) = (self.resolved, Arc::clone(&self.stages));
        self.session
            .run(Stage::Decoder, move |state| {
                let _cancel = cancel_scope::<S>();
                let model = &state.model;
                if let Some(decoder) = &mut state.decoder {
                    if let Some(select) = S::output_selector() {
                        select(decoder, resolved);
                    }
                    return decode(decoder, &model.weights, audio);
                }
                let quote = stages.decoder_quote(model)?;
                let mut decoder = allocate_session(
                    quote,
                    || stages.build_decoder(model),
                    S::decoder_bytes,
                    S::Error::from,
                )?;
                decode(&mut decoder, &model.weights, audio)
            })
            .map_err(S::Error::from)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::{AutoGpuPolicy, GgmlDecodeOutputContract};
    use crate::models::native_execution_services::session::NEXT_CHECKOUT_WAIT;
    use crate::models::native_execution_services::{
        ActivationReservationContext, install_activation_reservation_context,
        install_native_execution_services, test_native_execution_services,
    };
    use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
    use std::{
        fs,
        path::Path,
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    const WAIT: Duration = Duration::from_secs(5);
    const ARCH: &str = crate::arch::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID;
    static LOADS: AtomicUsize = AtomicUsize::new(0);

    type Binding = SourceBinding;

    struct FixtureStages;

    impl ModelStages for FixtureStages {
        type ModelData = Binding;
        type Encoder = (thread::ThreadId, Arc<memmap2::Mmap>);
        type Decoder = ();
        type Error = SessionError;

        fn model_variant(backend: GgmlCpuGraphBackend) -> bool {
            backend == GgmlCpuGraphBackend::Cpu
        }

        fn load_model(
            proof: &GgufRuntimeSourcePreflight,
            _: GgmlCpuGraphBackend,
        ) -> Result<Binding, SessionError> {
            LOADS.fetch_add(1, Ordering::Relaxed);
            SourceBinding::load(proof, "binding test").map_err(ownership_error)
        }
        fn build_encoder(
            &self,
            model: &LoadedModel<Self::ModelData>,
        ) -> Result<Self::Encoder, SessionError> {
            let proof = &model.preflight;
            Ok((
                thread::current().id(),
                proof.runtime_source().backing_mmap(),
            ))
        }
        fn build_decoder(&self, _: &LoadedModel<Self::ModelData>) -> Result<(), SessionError> {
            Ok(())
        }
        fn decoder_quote(
            &self,
            _: &LoadedModel<Self::ModelData>,
        ) -> Result<SystemMemoryAllocationQuote, SessionError> {
            SystemMemoryAllocationQuote::new("unit decoder", 0, 0).map_err(ownership_error)
        }
        fn decoder_bytes(_: &()) -> Result<u64, String> {
            Ok(0)
        }
    }

    fn fixture_pack(path: &Path) -> VerifiedPack {
        let source = crate::validate_ggml_runtime_source_path(path).unwrap();
        VerifiedPack::from_unverified_preflight_for_test(
            GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap(),
            ARCH,
        )
    }

    fn observe(session: &ModelSession<FixtureStages>) -> (thread::ThreadId, [u8; 4]) {
        session
            .run_encoder(|(owner, mapping), _| {
                assert_eq!(*owner, thread::current().id());
                Ok((*owner, mapping[..4].try_into().unwrap()))
            })
            .unwrap()
    }

    // A subprocess keeps the content store independent of the user's and
    // of other tests. The tiny fixtures exercise real mappings and admission.
    fn in_isolated_store() -> bool {
        const FIXTURE_CHILD: &str = "OPENASR_TEST_MODEL_EXECUTOR_STORE";
        if std::env::var_os(FIXTURE_CHILD).is_none() {
            let home = tempfile::tempdir().unwrap();
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", thread::current().name().unwrap(), "--nocapture"])
                    .env("OPENASR_HOME", home.path())
                    .env_remove("OPENASR_MODELS_DIR")
                    .env(FIXTURE_CHILD, "1")
                    .status()
                    .unwrap()
                    .success()
            );
            return false;
        }
        true
    }

    #[test]
    fn combined_file_checkout_uses_only_the_cpu_file_budget_and_preserves_stage_grants() {
        use crate::ggml_runtime::RequestBackendPreference;
        use crate::models::ggml_asr_executor::{
            GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrPreparedAudioView,
        };
        use crate::models::graph_runtime_config::{
            install_request_inference_threads_override, request_inference_threads_override,
        };
        use crate::models::native_execution_services::session::{
            test_active_cpu_file_sessions, test_cpu_preparing_count,
        };

        if !in_isolated_store() {
            return;
        }
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let _cohort =
            install_activation_reservation_context(Some(ActivationReservationContext::mint()));
        let dir = tempfile::tempdir().unwrap();
        let loose = dir.path().join("fixture.oasr");
        write_tiny_gguf_runtime_source(
            &loose,
            &TinyGgufFixtureSpec::new(Default::default()).with_tensor_shape("test", vec![8]),
        )
        .unwrap();
        let cpu = ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::CpuOnly),
            AutoGpuPolicy::Never,
        );
        let gpu = ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::Accelerated),
            AutoGpuPolicy::Never,
        );
        assert!(gpu.backend().is_gpu_class());
        let mut request = GgmlAsrExecutionViewRequest {
            execution_services: Arc::clone(&services),
            decoder_state: GgmlAsrDecoderState::NoPersistentState,
            verified_pack: fixture_pack(&loose),
            selected_family: crate::arch::builtin_adapter_descriptor(ARCH),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(vec![]),
            request_options: Default::default(),
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime: cpu,
            execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                "file admission",
            )),
        };
        let executor =
            ModelExecutor::new("file-admission-test", SessionPoolLimits::new(1, 1024, 1));
        let encoder = GgmlCpuGraphConfig {
            backend: cpu.backend(),
            n_threads: Some(2),
            use_scheduler: true,
            ..GgmlCpuGraphConfig::conservative_default()
        };
        let configs = [
            encoder,
            GgmlCpuGraphConfig {
                n_threads: Some(1),
                ..encoder
            },
        ];
        let grant = || {
            (
                test_active_cpu_file_sessions(),
                request_inference_threads_override(),
            )
        };
        let encode =
            move |_: &mut (thread::ThreadId, Arc<memmap2::Mmap>), _: &Binding, ()| Ok(grant());
        let decode = move |_: &mut (), _: &Binding, first| Ok((first, grant()));

        assert_eq!(grant(), (0, None));
        let baseline = executor
            .execute(
                &request,
                FixtureStages,
                ViewCpu::Live(Some(configs)),
                false,
                || Ok(()),
                encode,
                decode,
            )
            .unwrap();
        {
            let (file, ()) = executor
                .checkout_file(&request, FixtureStages, configs, || {
                    assert_eq!(test_cpu_preparing_count(), 1);
                    Ok(())
                })
                .unwrap();
            assert_eq!(test_cpu_preparing_count(), 0);
            assert_eq!(file.run((), encode, decode).unwrap(), baseline);
            for (files, threads) in [baseline.0, baseline.1] {
                assert_eq!(files, 1);
                assert!(threads.is_some_and(|n| n > 0));
            }
        }
        assert_eq!(grant(), (0, None));
        let stream = executor
            .checkout(
                &request.verified_pack,
                cpu,
                FixtureStages,
                None,
                Arc::default(),
            )
            .unwrap();
        assert_eq!(
            stream.run((), encode, decode).unwrap(),
            ((0, None), (0, None))
        );
        drop(stream);

        let logical = std::thread::available_parallelism().map_or(1, usize::from);
        for (requested, expected) in [(1, 1), (logical + 1, logical)] {
            let _threads = install_request_inference_threads_override(Some(requested));
            let grants = executor
                .execute(
                    &request,
                    FixtureStages,
                    configs,
                    false,
                    || Ok(()),
                    encode,
                    decode,
                )
                .unwrap();
            assert_eq!(grants, ((1, Some(expected)), (1, Some(expected))));
        }

        // The fixture has no device kernels, so this checks accelerated admission
        // even on hosts without an accelerator.
        request.resolved_runtime = gpu;
        request.backend_preference = GgmlAsrBackendPreference::Accelerated;
        let config = GgmlCpuGraphConfig {
            backend: gpu.backend(),
            ..encoder
        };
        let (file, ()) = executor
            .checkout_file(&request, FixtureStages, [config; 2], || {
                assert_eq!(test_cpu_preparing_count(), 0);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            file.run((), encode, decode).unwrap(),
            ((0, None), (0, None))
        );
    }

    #[test]
    fn long_checkout_pins_generation_waits_and_returns_to_the_shared_pool() {
        if !in_isolated_store() {
            return;
        }
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let cohort = ActivationReservationContext::mint();
        let _cohort = install_activation_reservation_context(Some(cohort));
        let dir = tempfile::tempdir().unwrap();
        let loose = dir.path().join("fixture.oasr");
        write_tiny_gguf_runtime_source(
            &loose,
            &TinyGgufFixtureSpec::new(Default::default()).with_tensor_shape("test", vec![8]),
        )
        .unwrap();
        let loose_pack = fixture_pack(&loose);
        let root = crate::content_store::default_models_root().unwrap();
        let digest = loose_pack.content_id().strip_prefix("sha256:").unwrap();
        let object = crate::content_store::object_path(&root, digest).unwrap();
        fs::create_dir_all(object.parent().unwrap()).unwrap();
        let install = || {
            fs::copy(&loose, &object).unwrap();
            crate::content_store::seal_object(&object).unwrap();
            fixture_pack(&object)
        };
        let pack = install();
        let executor = ModelExecutor::new("long-checkout-test", SessionPoolLimits::new(1, 1024, 1));
        let resolved = ResolvedFamilyRuntimeInput::resolve(None, AutoGpuPolicy::Never);
        let cpu = Some([GgmlCpuGraphConfig::conservative_default(); 2]);
        let checkout = |pack: &VerifiedPack| {
            executor.checkout(pack, resolved, FixtureStages, cpu, Arc::default())
        };
        let stream = checkout(&pack).unwrap();
        assert!(
            executor
                .ready_model(pack.preflight(), GgmlCpuGraphBackend::Cpu)
                .is_some()
        );
        assert!(
            executor
                .ready_model(pack.preflight(), GgmlCpuGraphBackend::Metal)
                .is_none()
        );
        let (first, magic) = observe(&stream);
        assert_eq!(&magic, b"GGUF");
        let with_waiting_file = |control: Arc<TranscriptionControl>, action: &mut dyn FnMut()| {
            struct CancelOnExit(Arc<TranscriptionControl>);
            impl Drop for CancelOnExit {
                fn drop(&mut self) {
                    self.0.request_cancel();
                }
            }
            let cancel_on_exit = CancelOnExit(Arc::clone(&control));
            let (wait, waiting) = mpsc::channel();
            let (done, result) = mpsc::channel();
            let executor = &executor;
            let pack = &pack;
            let services = &services;
            thread::scope(|scope| {
                let _cancel_on_exit = cancel_on_exit;
                scope.spawn(move || {
                    let _root = install_native_execution_services(services);
                    let _cohort = install_activation_reservation_context(Some(cohort));
                    NEXT_CHECKOUT_WAIT.set(Some(wait));
                    let file = executor
                        .checkout_with_scope(
                            pack,
                            resolved,
                            FixtureStages,
                            cpu,
                            // Shared/device admission retains the original single cap.
                            CpuPermitScope::Session { cpu_lane: false },
                            false,
                            control,
                            |_, _| Ok(()),
                        )
                        .map(|(session, ())| observe(&session).0);
                    done.send(file).unwrap();
                });
                waiting.recv_timeout(WAIT).unwrap();
                assert!(result.try_recv().is_err());
                action();
                result.recv_timeout(WAIT).unwrap()
            })
        };
        let cancel = Arc::new(TranscriptionControl::new());
        let error =
            with_waiting_file(Arc::clone(&cancel), &mut || cancel.request_cancel()).unwrap_err();
        assert!(error.to_string().contains("canceled"));
        let mut stream = Some(stream);
        // The lease is published on drop and wakes the waiter with the same actor.
        let file = with_waiting_file(Arc::default(), &mut || drop(stream.take())).unwrap();
        assert_eq!(file, first);

        let stream = checkout(&pack).unwrap();
        let error = with_waiting_file(Arc::default(), &mut || executor.evict(pack.content_id()))
            .unwrap_err();
        assert!(error.to_string().contains("evicted"));
        assert_eq!(observe(&stream), (first, magic));
        drop(stream);
        assert_eq!(executor.resident.usage_for_test().0, 0);

        let stream = checkout(&pack).unwrap();
        let pinned = observe(&stream);
        // Replace with the same bytes at the same name but a different inode.
        fs::rename(&object, object.with_extension("previous")).unwrap();
        let replacement = install();
        assert_eq!(pack.content_id(), replacement.content_id());
        assert!(checkout(&pack).is_err());
        let replacement_stream = checkout(&replacement).unwrap();
        assert_ne!(observe(&replacement_stream).0, pinned.0);
        assert_eq!(observe(&stream), pinned);
        drop(stream);
        assert_eq!(executor.resident.usage_for_test().0, 0);

        #[cfg(unix)]
        {
            assert!(crate::content_store::remove_object(&root, digest).unwrap() > 0);
            assert!(checkout(&replacement).is_err());
            assert_eq!(observe(&replacement_stream).1, magic);
            drop(replacement_stream);
        }
        #[cfg(windows)]
        {
            use crate::content_store::{ContentStoreError, remove_object};
            assert!(matches!(
                remove_object(&root, digest), Err(ContentStoreError::Io { source, .. })
                    if source.kind() == std::io::ErrorKind::PermissionDenied
            ));
            assert_eq!(observe(&replacement_stream).1, magic);
            // Keep a proof for the stale checkout without pinning the Windows mapping.
            let snapshot = replacement
                .preflight()
                .immutable_snapshot_matching_content_id(replacement.content_id())
                .unwrap();
            let stale = VerifiedPack::from_unverified_preflight_for_test(snapshot, ARCH);
            drop(replacement_stream);
            executor.evict(replacement.content_id());
            drop(replacement);
            assert!(remove_object(&root, digest).unwrap() > 0);
            assert!(checkout(&stale).is_err());
        }
        assert_eq!(executor.resident.usage_for_test().0, 0);
    }

    // Windows does not permit deleting an actively mapped pack.
    #[cfg(unix)]
    #[test]
    fn local_sessions_reuse_and_reject_changed_generations() {
        use crate::models::native_execution_services::session::with_committed_cache_journal;
        use std::{
            io::{Seek, SeekFrom, Write},
            time::SystemTime,
        };

        if !in_isolated_store() {
            return;
        }
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let _cohort =
            install_activation_reservation_context(Some(ActivationReservationContext::mint()));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("local.oasr");
        write_tiny_gguf_runtime_source(
            &path,
            &TinyGgufFixtureSpec::new(Default::default()).with_tensor_shape("test", vec![8]),
        )
        .unwrap();
        let executor = ModelExecutor::new("local-reuse-test", SessionPoolLimits::new(2, 1024, 1));
        let resolved = ResolvedFamilyRuntimeInput::resolve(None, AutoGpuPolicy::Never);
        let checkout = |pack: &VerifiedPack| {
            executor.checkout(pack, resolved, FixtureStages, None, Arc::default())
        };
        let loads = || LOADS.load(Ordering::Relaxed);
        let mappings = || services.memory_broker().pack_weight_residency_live_count();
        let original = fixture_pack(&path);
        let first = observe(&checkout(&original).unwrap()).0;
        assert_eq!(first, observe(&checkout(&fixture_pack(&path)).unwrap()).0);
        assert_eq!(loads(), 1);

        // Change the name after the session has been returned to the journal,
        // but before commit can put it back in the idle pool.
        with_committed_cache_journal(|| {
            drop(checkout(&original).unwrap());
            let previous = path.with_extension("previous");
            fs::rename(&path, &previous).unwrap();
            fs::copy(&previous, &path).unwrap();
        });
        assert_eq!(executor.resident.usage_for_test().0, 0);
        assert!(checkout(&original).is_err());
        let replacement = fixture_pack(&path);
        assert_eq!(original.content_id(), replacement.content_id());
        let held = checkout(&replacement).unwrap();
        let second = observe(&held).0;
        assert_ne!(first, second);
        assert_eq!(loads(), 2);
        assert_eq!(mappings(), 1);

        // Rewrite tensor bytes without replacing the inode or changing size.
        let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        file.write_all(&[0x11]).unwrap();
        file.set_times(fs::FileTimes::new().set_modified(SystemTime::UNIX_EPOCH + WAIT))
            .unwrap();
        drop(file);
        drop(held);
        assert_eq!(executor.resident.usage_for_test().0, 0);
        assert!(checkout(&replacement).is_err());
        let rewritten = fixture_pack(&path);
        let held = checkout(&rewritten).unwrap();
        let third = observe(&held).0;
        assert_ne!(second, third);
        assert_eq!(loads(), 3);
        assert_eq!(mappings(), 1);

        let bytes = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(checkout(&rewritten).is_err());
        fs::write(&path, bytes).unwrap();
        drop(held);
        assert_eq!(executor.resident.usage_for_test().0, 0);
        assert!(checkout(&rewritten).is_err());
        let recreated = fixture_pack(&path);
        assert_eq!(rewritten.content_id(), recreated.content_id());
        let fourth = observe(&checkout(&recreated).unwrap()).0;
        assert_ne!(third, fourth);
        assert_eq!(loads(), 4);
        assert_eq!(mappings(), 1);

        // Use a hard link so that only the source key, not content or inode,
        // distinguishes sealed and direct forms of the same model.
        let root = crate::content_store::default_models_root().unwrap();
        let digest = recreated.content_id().strip_prefix("sha256:").unwrap();
        let object = crate::content_store::object_path(&root, digest).unwrap();
        fs::create_dir_all(object.parent().unwrap()).unwrap();
        fs::hard_link(&path, &object).unwrap();
        crate::content_store::seal_object(&object).unwrap();
        let installed = fixture_pack(&object);
        assert_eq!(recreated.content_id(), installed.content_id());
        assert_eq!(
            recreated
                .preflight()
                .runtime_source()
                .strong_file_identity(),
            installed
                .preflight()
                .runtime_source()
                .strong_file_identity()
        );
        let installed_thread = observe(&checkout(&installed).unwrap()).0;
        assert_ne!(fourth, installed_thread);
        assert_eq!(observe(&checkout(&recreated).unwrap()).0, fourth);
        assert_eq!(loads(), 5);

        executor.evict(recreated.content_id());
        assert_eq!(executor.resident.usage_for_test().0, 0);
        assert_eq!(mappings(), 0);
        let after_evict = observe(&checkout(&recreated).unwrap()).0;
        assert_ne!(fourth, after_evict);
        assert_eq!(loads(), 6);
        assert_eq!(mappings(), 1);
        executor.clear();
        assert_eq!(executor.resident.usage_for_test().0, 0);
        assert_eq!(mappings(), 0);
        assert_ne!(after_evict, observe(&checkout(&recreated).unwrap()).0);
        assert_eq!(loads(), 7);
    }

    #[test]
    fn local_concurrent_checkouts_share_model_and_reuse_after_cancel() {
        if !in_isolated_store() {
            return;
        }
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let cohort = ActivationReservationContext::mint();
        let _cohort = install_activation_reservation_context(Some(cohort));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("local.oasr");
        write_tiny_gguf_runtime_source(
            &path,
            &TinyGgufFixtureSpec::new(Default::default()).with_tensor_shape("test", vec![8]),
        )
        .unwrap();
        let pack = fixture_pack(&path);
        let executor =
            ModelExecutor::new("local-concurrent-test", SessionPoolLimits::new(2, 1024, 2));
        let resolved = ResolvedFamilyRuntimeInput::resolve(None, AutoGpuPolicy::Never);
        let checkout = |control| executor.checkout(&pack, resolved, FixtureStages, None, control);
        let control = Arc::new(TranscriptionControl::new());
        let workers = thread::scope(|scope| {
            let (started, peer) = mpsc::channel();
            let (finish, release) = mpsc::channel::<()>();
            let services = &services;
            let checkout = &checkout;
            scope.spawn(move || {
                let _root = install_native_execution_services(services);
                let _cohort = install_activation_reservation_context(Some(cohort));
                let session = checkout(Arc::default()).unwrap();
                started.send(observe(&session).0).unwrap();
                let _ = release.recv_timeout(WAIT);
            });
            let session = checkout(Arc::clone(&control)).unwrap();
            let first = observe(&session).0;
            let second = peer.recv_timeout(WAIT).unwrap();
            assert_ne!(first, second);
            assert_eq!(LOADS.load(Ordering::Relaxed), 1);
            session
                .run_encoder(move |_, _| {
                    control.request_cancel();
                    assert!(thread_job_cancel_requested());
                    Ok(())
                })
                .unwrap();
            assert!(session.run_encoder(|_, _| Ok(())).is_err());
            drop(finish);
            [first, second]
        });
        let resumed = checkout(Arc::default()).unwrap();
        assert!(workers.contains(&observe(&resumed).0));
        assert_eq!(LOADS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn model_lru_retires_idle_and_busy_sessions_without_duplicate_weight_charges() {
        use crate::device::execution_memory::MemoryDomainKey;
        use crate::models::admitted_host_object_cache::DEFAULT_ADMITTED_HOST_OBJECT_CACHE_MAX_ENTRIES as LIMIT;

        if !in_isolated_store() {
            return;
        }
        let services = test_native_execution_services();
        let _root = install_native_execution_services(&services);
        let _cohort =
            install_activation_reservation_context(Some(ActivationReservationContext::mint()));
        let dir = tempfile::tempdir().unwrap();
        let root = crate::content_store::default_models_root().unwrap();
        let packs = (0..=LIMIT)
            .map(|i| {
                let loose = dir.path().join(format!("fixture-{i}.oasr"));
                write_tiny_gguf_runtime_source(
                    &loose,
                    &TinyGgufFixtureSpec::new(Default::default())
                        .with_tensor_shape(format!("tensor-{i}"), vec![8]),
                )
                .unwrap();
                let pack = fixture_pack(&loose);
                let digest = pack.content_id().strip_prefix("sha256:").unwrap();
                let object = crate::content_store::object_path(&root, digest).unwrap();
                fs::create_dir_all(object.parent().unwrap()).unwrap();
                fs::copy(loose, &object).unwrap();
                crate::content_store::seal_object(&object).unwrap();
                fixture_pack(&object)
            })
            .collect::<Vec<_>>();
        let executor =
            ModelExecutor::new("model-lru-test", SessionPoolLimits::new(LIMIT + 1, 1024, 1));
        let resolved = ResolvedFamilyRuntimeInput::resolve(None, AutoGpuPolicy::Never);
        let checkout = |index: usize| {
            executor
                .checkout(&packs[index], resolved, FixtureStages, None, Arc::default())
                .unwrap()
        };
        let ready =
            |index: usize| executor.ready_model(packs[index].preflight(), resolved.backend());
        let bytes = || {
            services
                .memory_broker()
                .usage(&MemoryDomainKey::SystemMemory)
                .committed_bytes
        };

        let start = bytes();
        let first = observe(&checkout(0)).0;
        let one = bytes() - start;
        assert!(one > 0);
        for index in 1..=LIMIT {
            drop(checkout(index));
        }
        let full = start + one * LIMIT as u64;
        assert!(ready(0).is_none());
        let keeper = observe(&checkout(2)).0;
        assert_eq!(bytes(), full, "evicted idle session kept its model charged");
        let held = checkout(0);
        let replacement = observe(&held);
        assert_ne!(replacement.0, first);
        assert_eq!(
            bytes(),
            full,
            "reloading the first pack must charge only one copy"
        );
        assert_eq!(
            observe(&checkout(2)).0,
            keeper,
            "a still-cached peer was retired"
        );

        // Make the held actor's model oldest and evict it without stopping its work.
        for index in 2..=LIMIT {
            drop(checkout(index));
        }
        drop(checkout(1));
        assert!(ready(0).is_none());
        assert_eq!(observe(&held), replacement);
        assert_eq!(
            bytes(),
            full + one,
            "the in-flight lease still owns its model"
        );
        drop(held);
        assert_eq!(
            bytes(),
            full,
            "the evicted in-flight lease must retire on return"
        );
        assert_eq!(executor.resident.usage_for_test().0, LIMIT);
    }

    #[test]
    fn only_selectable_output_is_left_out_of_the_session_identity() {
        let [tokens, scores] = [
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
            GgmlDecodeOutputContract::CompleteScores,
        ]
        .map(|contract| {
            ResolvedFamilyRuntimeInput::resolve_with_output_contract(
                None,
                AutoGpuPolicy::Never,
                contract,
            )
        });
        assert_ne!(tokens, scores);
        assert_eq!(graph_identity(tokens, true), graph_identity(scores, true));
        assert_ne!(graph_identity(tokens, false), graph_identity(scores, false));
    }
}
