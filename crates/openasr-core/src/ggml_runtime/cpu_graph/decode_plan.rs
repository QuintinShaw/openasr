use super::capabilities::{resolve_native_gqa_capability, selected_backend_device};
use super::{
    AutoGpuPolicy, ExecutionProvider, GgmlBackendCapabilities, GgmlCpuGraphBackend,
    GgmlCpuGraphConfig, GgmlNativeGqaCapability, RequestBackendPreference, RouteDeviceKind,
};

/// Request features that need a complete logits or score row. Any one of these
/// forces the shared planner onto `FullLogits` or `CompleteScores`; they never
/// authorize compact native selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GgmlDecodeLogitsConsumers {
    phrase_bias: bool,
    timestamps: bool,
    suppression: bool,
    debug_logits: bool,
    host_visible: bool,
}

impl GgmlDecodeLogitsConsumers {
    pub const fn none() -> Self {
        Self {
            phrase_bias: false,
            timestamps: false,
            suppression: false,
            debug_logits: false,
            host_visible: false,
        }
    }

    pub const fn new(
        phrase_bias: bool,
        timestamps: bool,
        suppression: bool,
        debug_logits: bool,
    ) -> Self {
        Self {
            phrase_bias,
            timestamps,
            suppression,
            debug_logits,
            host_visible: false,
        }
    }

    pub const fn with_phrase_bias(mut self, active: bool) -> Self {
        self.phrase_bias = active;
        self
    }

    pub const fn with_timestamps(mut self, active: bool) -> Self {
        self.timestamps = active;
        self
    }

    pub const fn with_suppression(mut self, active: bool) -> Self {
        self.suppression = active;
        self
    }

    pub const fn with_debug_logits(mut self, active: bool) -> Self {
        self.debug_logits = active;
        self
    }

    pub const fn with_host_visible(mut self, active: bool) -> Self {
        self.host_visible = active;
        self
    }

    pub const fn requires_complete_logits(self) -> bool {
        self.phrase_bias
            || self.timestamps
            || self.suppression
            || self.debug_logits
            || self.host_visible
    }
}

/// Request/result contract consumed by the shared output planner.
///
/// The variants name the result contract, not an optimization hint. Token
/// families request `NativeFirstMaxTokenOrFullLogits`: the native compact
/// result is used only with complete evidence and otherwise falls back to
/// `FullLogits`. `CompleteScores` is reserved for a host oracle that consumes
/// the complete score vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GgmlDecodeOutputContract {
    /// Return the complete logits tensor.
    FullLogits,
    /// Return the complete score vector required by a host score oracle.
    CompleteScores,
    /// Return a native first-max token when proven, otherwise full logits.
    #[default]
    NativeFirstMaxTokenOrFullLogits,
}

/// Compatibility alias for callers that still use the request-oriented name.
pub type GgmlRequestOutputRequirement = GgmlDecodeOutputContract;

/// Immutable output decision shared by family graph code and runtime ownership.
///
/// `FullLogits` and `CompleteScores` are distinct complete-result contracts.
/// `NativeFirstMaxToken` is selected only when the shared runtime has internal
/// evidence for that exact capability; unknown evidence falls back uniquely to
/// `FullLogits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlDecodeOutputPlan {
    FullLogits,
    CompleteScores,
    NativeFirstMaxToken,
}

/// Reuse decision resolved alongside the output plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GgmlDecodeReuseMode {
    #[default]
    FreshGraph,
    ReusableGraph,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum GgmlLaneEvidence {
    Unknown,
    Validated,
}

impl GgmlLaneEvidence {
    const fn is_validated(self) -> bool {
        matches!(self, Self::Validated)
    }
}

/// Internal evidence for a native compact token result. Generic first/last
/// maximum semantics are deliberately not capabilities: they cannot authorize
/// the native result contract without the selected device's complete proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GgmlLaneCompactSelectorEvidence {
    first_max: GgmlLaneEvidence,
    last_max: GgmlLaneEvidence,
    native_first_max_token: GgmlLaneEvidence,
}

impl GgmlLaneCompactSelectorEvidence {
    const fn unknown() -> Self {
        Self {
            first_max: GgmlLaneEvidence::Unknown,
            last_max: GgmlLaneEvidence::Unknown,
            native_first_max_token: GgmlLaneEvidence::Unknown,
        }
    }

    const fn supports_native_first_max_token(self) -> bool {
        self.native_first_max_token.is_validated()
    }
}

/// The five persistent-graph dimensions remain planner-internal evidence. A
/// lane cannot expose reusable execution to a family until every dimension is
/// validated for that lane and graph contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GgmlLaneReuseEvidence {
    pub(super) persistent_input_refresh: GgmlLaneEvidence,
    pub(super) persistent_output_refresh: GgmlLaneEvidence,
    pub(super) reusable_kv_graph: GgmlLaneEvidence,
    pub(super) scheduler_compatibility: GgmlLaneEvidence,
    pub(super) capture_compatibility: GgmlLaneEvidence,
}

impl GgmlLaneReuseEvidence {
    pub(super) const fn mode(self) -> GgmlDecodeReuseMode {
        if self.is_validated() {
            GgmlDecodeReuseMode::ReusableGraph
        } else {
            GgmlDecodeReuseMode::FreshGraph
        }
    }

    const fn validated() -> Self {
        Self {
            persistent_input_refresh: GgmlLaneEvidence::Validated,
            persistent_output_refresh: GgmlLaneEvidence::Validated,
            reusable_kv_graph: GgmlLaneEvidence::Validated,
            scheduler_compatibility: GgmlLaneEvidence::Validated,
            capture_compatibility: GgmlLaneEvidence::Validated,
        }
    }

    const fn unknown() -> Self {
        Self {
            persistent_input_refresh: GgmlLaneEvidence::Unknown,
            persistent_output_refresh: GgmlLaneEvidence::Unknown,
            reusable_kv_graph: GgmlLaneEvidence::Unknown,
            scheduler_compatibility: GgmlLaneEvidence::Unknown,
            capture_compatibility: GgmlLaneEvidence::Unknown,
        }
    }

    pub(super) const fn is_validated(self) -> bool {
        self.persistent_input_refresh.is_validated()
            && self.persistent_output_refresh.is_validated()
            && self.reusable_kv_graph.is_validated()
            && self.scheduler_compatibility.is_validated()
            && self.capture_compatibility.is_validated()
    }
}

/// Backend-neutral lane evidence. The six dimensions are deliberately kept
/// behind the shared planner rather than becoming family-composed capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GgmlLaneDecodeEvidence {
    compact_selector: GgmlLaneCompactSelectorEvidence,
    pub(super) reuse: GgmlLaneReuseEvidence,
}

impl GgmlLaneDecodeEvidence {
    pub(super) const fn unknown() -> Self {
        Self {
            compact_selector: GgmlLaneCompactSelectorEvidence::unknown(),
            reuse: GgmlLaneReuseEvidence::unknown(),
        }
    }

    /// Proven CPU compact evidence. Reuse stays unknown, so the planner still
    /// emits FreshGraph even when native first-max is authorized.
    const fn cpu_native_first_max_token() -> Self {
        Self {
            compact_selector: GgmlLaneCompactSelectorEvidence {
                first_max: GgmlLaneEvidence::Unknown,
                last_max: GgmlLaneEvidence::Unknown,
                native_first_max_token: GgmlLaneEvidence::Validated,
            },
            reuse: GgmlLaneReuseEvidence::unknown(),
        }
    }

    /// HIP and Vulkan local-dev qualification passed real-family token
    /// evidence.v1 with resident-KV graphs. Compact first-max stays unproven,
    /// so the planner keeps FullLogits while authorizing reusable graphs.
    const fn gpu_reusable_full_logits() -> Self {
        Self {
            compact_selector: GgmlLaneCompactSelectorEvidence::unknown(),
            reuse: GgmlLaneReuseEvidence::validated(),
        }
    }

    pub(super) const fn validated_native_first_max_token() -> Self {
        Self {
            compact_selector: GgmlLaneCompactSelectorEvidence {
                first_max: GgmlLaneEvidence::Unknown,
                last_max: GgmlLaneEvidence::Unknown,
                native_first_max_token: GgmlLaneEvidence::Validated,
            },
            reuse: GgmlLaneReuseEvidence::validated(),
        }
    }

    #[cfg(test)]
    pub(super) const fn validated_generic_first_max_only() -> Self {
        Self {
            compact_selector: GgmlLaneCompactSelectorEvidence {
                first_max: GgmlLaneEvidence::Validated,
                last_max: GgmlLaneEvidence::Unknown,
                native_first_max_token: GgmlLaneEvidence::Unknown,
            },
            reuse: GgmlLaneReuseEvidence::unknown(),
        }
    }

    #[cfg(test)]
    pub(super) const fn validated_generic_last_max_only() -> Self {
        Self {
            compact_selector: GgmlLaneCompactSelectorEvidence {
                first_max: GgmlLaneEvidence::Unknown,
                last_max: GgmlLaneEvidence::Validated,
                native_first_max_token: GgmlLaneEvidence::Unknown,
            },
            reuse: GgmlLaneReuseEvidence::unknown(),
        }
    }
}

// Scope the new graph contract to Metal. Receipts for other lanes still
// describe the same policy and remain comparable to their existing evidence.
const fn decode_lane_evidence_revision(metal: bool) -> u64 {
    if metal { 4 } else { 2 }
}

/// Conditional planner policy for an admitted provider lane, not proof that a
/// device exists or that a particular request executed on it. Qualification
/// still requires live placement, graph lifecycle and complete-output evidence.
pub(crate) fn provider_decode_reuse_policy(
    provider: ExecutionProvider,
) -> (GgmlDecodeReuseMode, u64) {
    let evidence = if gpu_reuse_is_proven(provider) {
        GgmlLaneDecodeEvidence::gpu_reusable_full_logits()
    } else {
        GgmlLaneDecodeEvidence::unknown()
    };
    (
        evidence.reuse.mode(),
        decode_lane_evidence_revision(provider == ExecutionProvider::Metal),
    )
}

fn lane_decode_evidence_for_preference(
    preference: Option<&RequestBackendPreference>,
    backend: GgmlCpuGraphBackend,
    reusable_compact: bool,
) -> GgmlLaneDecodeEvidence {
    let Some(device) = selected_backend_device(preference, backend) else {
        return GgmlLaneDecodeEvidence::unknown();
    };
    let capabilities = GgmlBackendCapabilities::resolve(backend, &device.name)
        .with_native_argmax_first_op(device.supports_argmax_first());
    let provider = ExecutionProvider::from_backend_name(&device.name);
    lane_decode_evidence_for_backend_capabilities(backend, capabilities, provider, reusable_compact)
}

pub(super) fn lane_decode_evidence_for_backend_capabilities(
    backend: GgmlCpuGraphBackend,
    capabilities: GgmlBackendCapabilities,
    provider: ExecutionProvider,
    reusable_compact: bool,
) -> GgmlLaneDecodeEvidence {
    // `supports_op` is only the native operator declaration. Compact
    // authorization also requires the proven evidence dimensions. Unknown
    // stays FullLogits.
    if capabilities.supports_native_argmax_first_op()
        && native_first_max_compact_is_proven(backend, provider, reusable_compact)
    {
        if backend == GgmlCpuGraphBackend::Cpu {
            GgmlLaneDecodeEvidence::cpu_native_first_max_token()
        } else {
            GgmlLaneDecodeEvidence::validated_native_first_max_token()
        }
    } else if gpu_reuse_is_proven(provider) {
        GgmlLaneDecodeEvidence::gpu_reusable_full_logits()
    } else {
        GgmlLaneDecodeEvidence::unknown()
    }
}

const fn gpu_reuse_is_proven(provider: ExecutionProvider) -> bool {
    // HIP gfx1200 local-dev qualification passed real-family token evidence.v1
    // with capture-on. Vulkan on the same GPU is capture-unsupported, but
    // keeping the ggml graph (ReusableGraph) is still far cheaper than
    // FreshGraph-per-token, which rebuilt FunASR/Qwen decode 3-8x. Compact
    // first-max stays unproven. CUDA on sm_86 produced the same JFK/longform
    // CUDA0 transcripts as the Vulkan reusable lane; leaving it FreshGraph
    // was a 2-8x RTF regression versus the 0.1.36 reusable CUDA sidecar.
    // Metal also reuses the graph, without requiring capture or compact output.
    matches!(
        provider,
        ExecutionProvider::Hip
            | ExecutionProvider::Vulkan
            | ExecutionProvider::Cuda
            | ExecutionProvider::Metal
    )
}

/// Exact CUDA, HIP, and Vulkan FullDevice lanes already share one encoder+
/// decoder actor on the families that built that owner. HIP was left out of
/// several copies of the gate, which split the same pack across two ggml
/// threads (two device weight uploads, two backends) on an otherwise proven
/// GPU route.
///
/// Vulkan (and rare CUDA/HIP builds) may omit a PCI `device_id`, so Exact by
/// physical key is unavailable. `addressability_for_device` still treats the
/// ggml `stable_id` as the cache/worker slot; requiring a PCI key here would
/// split the same pack again on those GPUs. `--device vulkan` also arrives as
/// `Accelerated` until execute installs the candidate lane: consult that lane
/// so actor threads keep the same proven owner.
pub(crate) fn exact_discrete_gpu_unified_owner_is_proven(
    preference: Option<&RequestBackendPreference>,
) -> bool {
    proven_discrete_gpu_provider(preference).is_some()
}

pub(crate) fn proven_discrete_gpu_provider(
    preference: Option<&RequestBackendPreference>,
) -> Option<ExecutionProvider> {
    if let Some(provider) = discrete_gpu_provider_from_exact_route(preference) {
        return Some(provider);
    }
    crate::models::native_execution_services::current_execution_lane().and_then(|lane| {
        discrete_gpu_provider_from_exact_route(Some(&lane.request_backend_preference()))
    })
}

fn discrete_gpu_provider_from_exact_route(
    preference: Option<&RequestBackendPreference>,
) -> Option<ExecutionProvider> {
    match preference {
        Some(RequestBackendPreference::Exact(route))
            if matches!(
                route.provider,
                ExecutionProvider::Cuda | ExecutionProvider::Hip | ExecutionProvider::Vulkan
            ) && matches!(route.kind, RouteDeviceKind::Accelerated)
                && !route.stable_id.is_empty() =>
        {
            Some(route.provider)
        }
        _ => None,
    }
}

pub(super) const fn native_first_max_compact_is_proven(
    backend: GgmlCpuGraphBackend,
    provider: ExecutionProvider,
    reusable_compact: bool,
) -> bool {
    // HIP also compiles the CUDA source; operator presence alone is not proof.
    match (backend, provider) {
        (GgmlCpuGraphBackend::Cpu, _) => true,
        (GgmlCpuGraphBackend::Gpu, ExecutionProvider::Cuda)
        | (GgmlCpuGraphBackend::Metal, ExecutionProvider::Metal) => {
            reusable_compact && gpu_reuse_is_proven(provider)
        }
        _ => false,
    }
}

pub(super) fn plan_decode_output(
    contract: GgmlDecodeOutputContract,
    evidence: GgmlLaneDecodeEvidence,
    consumers: GgmlDecodeLogitsConsumers,
) -> GgmlDecodeOutputPlan {
    if consumers.requires_complete_logits() {
        return match contract {
            GgmlDecodeOutputContract::CompleteScores => GgmlDecodeOutputPlan::CompleteScores,
            GgmlDecodeOutputContract::FullLogits
            | GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits => {
                GgmlDecodeOutputPlan::FullLogits
            }
        };
    }
    match contract {
        GgmlDecodeOutputContract::FullLogits => GgmlDecodeOutputPlan::FullLogits,
        GgmlDecodeOutputContract::CompleteScores => GgmlDecodeOutputPlan::CompleteScores,
        GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits
            if evidence.compact_selector.supports_native_first_max_token() =>
        {
            GgmlDecodeOutputPlan::NativeFirstMaxToken
        }
        GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits => {
            GgmlDecodeOutputPlan::FullLogits
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResolvedFamilyRuntimeInput {
    backend: GgmlCpuGraphBackend,
    native_gqa: GgmlNativeGqaCapability,
    output_contract: GgmlDecodeOutputContract,
    pub(super) decode_evidence: GgmlLaneDecodeEvidence,
    evidence_revision: u64,
    output_plan: GgmlDecodeOutputPlan,
    reuse_mode: GgmlDecodeReuseMode,
}

impl ResolvedFamilyRuntimeInput {
    /// Resolves a family's backend from its declared [`AutoGpuPolicy`] and an
    /// explicit request-backend preference -- never from a thread-local
    /// read. Callers convert their own preference value (e.g.
    /// `GgmlAsrBackendPreference::request_backend_override()`) and pass it
    /// straight in; this never installs anything, so there is no global
    /// state for a thread boundary to lose.
    ///
    /// This compatibility constructor defaults to the token-safe
    /// `NativeFirstMaxTokenOrFullLogits` contract. Score-vector families must
    /// call [`Self::resolve_with_output_contract`] and explicitly select
    /// `CompleteScores`.
    pub fn resolve(preference: Option<RequestBackendPreference>, policy: AutoGpuPolicy) -> Self {
        Self::resolve_with_output_contract(
            preference,
            policy,
            GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
        )
    }

    /// Resolves a family request with an explicit output contract. This is the
    /// required seam for score-vector host oracles and for token families that
    /// need the native-first-max/full-logits fallback contract.
    pub fn resolve_with_output_contract(
        preference: Option<RequestBackendPreference>,
        policy: AutoGpuPolicy,
        output_contract: GgmlDecodeOutputContract,
    ) -> Self {
        Self::resolve_with_output_contract_and_consumers(
            preference,
            policy,
            output_contract,
            GgmlDecodeLogitsConsumers::none(),
        )
    }

    /// Resolves a family request with an explicit output contract and the
    /// request features that consume complete logits or scores.
    pub fn resolve_with_output_contract_and_consumers(
        preference: Option<RequestBackendPreference>,
        policy: AutoGpuPolicy,
        output_contract: GgmlDecodeOutputContract,
        logits_consumers: GgmlDecodeLogitsConsumers,
    ) -> Self {
        Self::resolve_decode(preference, policy, output_contract, logits_consumers, false)
    }

    /// Reusable compact selection is qualified per graph, not for every
    /// family using a GPU runner. Unqualified callers keep their host oracle.
    pub(crate) fn resolve_decode(
        preference: Option<RequestBackendPreference>,
        policy: AutoGpuPolicy,
        output_contract: GgmlDecodeOutputContract,
        logits_consumers: GgmlDecodeLogitsConsumers,
        reusable_compact: bool,
    ) -> Self {
        let backend =
            GgmlCpuGraphConfig::resolve_family_backend_for_preference(preference.clone(), policy);
        // Only the distinct ARGMAX_FIRST declaration can qualify a scalar
        // result. Row consumers force complete output without changing KV reuse.
        let evidence =
            lane_decode_evidence_for_preference(preference.as_ref(), backend, reusable_compact);
        Self {
            backend,
            native_gqa: resolve_native_gqa_capability(preference.as_ref(), backend),
            output_contract,
            decode_evidence: evidence,
            evidence_revision: decode_lane_evidence_revision(backend == GgmlCpuGraphBackend::Metal),
            output_plan: plan_decode_output(output_contract, evidence, logits_consumers),
            reuse_mode: evidence.reuse.mode(),
        }
    }

    /// Compatibility spelling for callers using the former requirement name.
    /// The argument remains explicit, so it cannot silently select the
    /// score-vector fallback.
    pub fn resolve_with_output_requirement(
        preference: Option<RequestBackendPreference>,
        policy: AutoGpuPolicy,
        output_requirement: GgmlRequestOutputRequirement,
    ) -> Self {
        Self::resolve_with_output_contract(preference, policy, output_requirement)
    }

    /// Re-combine the already-resolved lane with extra request logits
    /// consumers. Placement and reuse evidence are unchanged.
    pub fn with_logits_consumers(self, logits_consumers: GgmlDecodeLogitsConsumers) -> Self {
        Self {
            output_plan: plan_decode_output(
                self.output_contract,
                self.decode_evidence,
                logits_consumers,
            ),
            ..self
        }
    }

    /// Only the qualified offline seq2seq plan can reuse CPU graphs. Keep the
    /// provider default fresh: reuse also admits batch and device-only paths
    /// that do not share this single-sequence KV contract. Unlike the LLM
    /// specialization, preserve both compact and host-logit selection.
    pub(crate) fn for_serial_cpu_seq2seq(mut self) -> Self {
        if self.backend == GgmlCpuGraphBackend::Cpu {
            self.decode_evidence.reuse = GgmlLaneReuseEvidence::validated();
            self.reuse_mode = self.decode_evidence.reuse.mode();
        }
        self
    }

    /// Specialize a serial, resident-KV CPU decoder without authorizing reuse
    /// for the provider at large. The selection contract is independent of KV.
    pub(crate) fn for_serial_cpu_resident_kv(self) -> Self {
        if self.backend != GgmlCpuGraphBackend::Cpu {
            return self;
        }
        let decode_evidence = GgmlLaneDecodeEvidence {
            compact_selector: GgmlLaneCompactSelectorEvidence::unknown(),
            reuse: GgmlLaneReuseEvidence::validated(),
        };
        Self {
            decode_evidence,
            output_plan: GgmlDecodeOutputPlan::FullLogits,
            reuse_mode: decode_evidence.reuse.mode(),
            ..self
        }
    }

    /// The backend resolved for this request, already passed through the
    /// family's own [`AutoGpuPolicy`] gate.
    pub fn backend(self) -> GgmlCpuGraphBackend {
        self.backend
    }

    /// Typed proof that the resolved execution lane is allowed to use ggml's
    /// native grouped-query attention broadcast. A coarse generic GPU choice
    /// is deliberately insufficient: discrete GPU enablement requires an
    /// Exact CUDA/Vulkan route, while HIP and unknown providers fail closed.
    pub(crate) fn native_gqa_capability(self) -> GgmlNativeGqaCapability {
        self.native_gqa
    }

    /// The explicit request/result contract selected by the family.
    pub fn output_contract(self) -> GgmlDecodeOutputContract {
        self.output_contract
    }

    /// Compatibility accessor for callers using the former requirement name.
    pub fn output_requirement(self) -> GgmlRequestOutputRequirement {
        self.output_contract
    }

    /// The single resolved output plan. Families must consume this result
    /// rather than combining backend facts or request features themselves.
    pub fn output_plan(self) -> GgmlDecodeOutputPlan {
        self.output_plan
    }

    /// Reuse mode is resolved independently from compact-output selection.
    pub fn reuse_mode(self) -> GgmlDecodeReuseMode {
        self.reuse_mode
    }

    /// Version of the planner-internal lane evidence used to freeze this
    /// output/reuse decision. Receipts bind to the revision, never to parsed
    /// diagnostic text.
    pub const fn evidence_revision(self) -> u64 {
        self.evidence_revision
    }
}
