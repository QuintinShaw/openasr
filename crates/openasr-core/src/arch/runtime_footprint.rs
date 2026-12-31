//! Backend-neutral resident-memory ownership contracts.
//!
//! The facet describes semantic resident topology only. It never prices native
//! allocations, names a provider, or chooses a platform path. A descriptor-owned
//! builder turns one verified source into a topology. Actual native allocations are quoted separately.

use crate::ggml_runtime::GgufRuntimeSourcePreflight;
use crate::models::pack_verifier::VerifiedPack;

/// Backend-neutral representation alternatives declared by a component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ResidentRepresentation {
    HostImportedBinding,
    DeviceCopiedBinding,
}

/// Lifecycle phase in which a resident component is materialized or used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ResidentPhase {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "native execution services match Load when filtering resident components"
        )
    )]
    Load,
    Prepare,
    Execute,
    Stream,
}

/// Lifetime boundary of a resident component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ResidentLifetime {
    ExecutionScope,
    Request,
    Session,
}

/// Checkout discipline for an owner-backed resident component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ResidentCheckout {
    Serialized { max_instances: u16 },
    Bounded { max_instances: u16 },
}

impl ResidentCheckout {
    pub(crate) const fn serialized() -> Self {
        Self::Serialized { max_instances: 1 }
    }

    pub(crate) const fn bounded(max_instances: u16) -> Self {
        Self::Bounded { max_instances }
    }

    pub(crate) const fn max_instances(self) -> u16 {
        match self {
            Self::Serialized { max_instances } | Self::Bounded { max_instances } => max_instances,
        }
    }

    pub(crate) const fn is_serialized(self) -> bool {
        matches!(self, Self::Serialized { .. })
    }
}

/// Request/session-scoped semantic state. It deliberately contains no byte
/// quote; shape oracles and the selected backend own physical pricing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SessionFootprintSpec {
    decoder_capacity: ResidentDecoderCapacity,
    active_slots: u16,
    max_sessions: u16,
}

impl SessionFootprintSpec {
    const fn new(
        decoder_capacity: ResidentDecoderCapacity,
        active_slots: u16,
        max_sessions: u16,
    ) -> Self {
        Self {
            decoder_capacity,
            active_slots,
            max_sessions,
        }
    }

    fn validate(self) -> Result<(), ResidentFootprintValidationError> {
        if self.active_slots == 0 || self.max_sessions == 0 {
            return Err(ResidentFootprintValidationError::ZeroSessionLimit);
        }
        if self.active_slots > self.max_sessions {
            return Err(ResidentFootprintValidationError::ActiveSlotsExceedSessions);
        }
        Ok(())
    }
}

/// One descriptor-owned semantic resident component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentComponentSpec {
    component: &'static str,
    variant: &'static str,
    phase: ResidentPhase,
    lifetime: ResidentLifetime,
    dependencies: &'static [&'static str],
    representations: &'static [ResidentRepresentation],
    checkout: ResidentCheckout,
    session: Option<SessionFootprintSpec>,
}

impl ResidentComponentSpec {
    const fn new(
        component: &'static str,
        variant: &'static str,
        phase: ResidentPhase,
        lifetime: ResidentLifetime,
        dependencies: &'static [&'static str],
        representations: &'static [ResidentRepresentation],
        checkout: ResidentCheckout,
        session: Option<SessionFootprintSpec>,
    ) -> Self {
        Self {
            component,
            variant,
            phase,
            lifetime,
            dependencies,
            representations,
            checkout,
            session,
        }
    }
    pub(crate) fn component(&self) -> &'static str {
        self.component
    }

    pub(crate) fn variant(&self) -> &'static str {
        self.variant
    }

    pub(crate) fn phase(&self) -> ResidentPhase {
        self.phase
    }

    pub(crate) fn lifetime(&self) -> ResidentLifetime {
        self.lifetime
    }

    pub(crate) fn dependencies(&self) -> &'static [&'static str] {
        self.dependencies
    }

    pub(crate) fn representations(&self) -> &'static [ResidentRepresentation] {
        self.representations
    }

    pub(crate) fn checkout(&self) -> ResidentCheckout {
        self.checkout
    }

    pub(crate) fn session(&self) -> Option<SessionFootprintSpec> {
        self.session
    }
}

/// Architecture identity is created by the descriptor seam, not supplied as a
/// free-form component/model string by a family module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ResidentArchitectureId(&'static str);

impl ResidentArchitectureId {
    pub(super) const fn from_descriptor(model_architecture: &'static str) -> Self {
        Self(model_architecture)
    }

    fn as_str(self) -> &'static str {
        self.0
    }
}

/// Preflight is always borrowed from the verified pack.
pub(super) struct ResidentTopologyInputs<'a> {
    verified_pack: &'a VerifiedPack,
    preflight: &'a GgufRuntimeSourcePreflight,
    session: &'a ResidentSessionEnvelope,
}

impl<'a> ResidentTopologyInputs<'a> {
    pub(super) fn new(
        verified_pack: &'a VerifiedPack,
        session: &'a ResidentSessionEnvelope,
    ) -> Self {
        Self {
            verified_pack,
            preflight: verified_pack.preflight(),
            session,
        }
    }
}

/// Dynamic request envelope used only for semantic session planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ResidentSessionEnvelope {
    decoder_capacity: ResidentDecoderCapacity,
    active_slots: u16,
    max_sessions: u16,
    deferred_dynamic_session: bool,
}

impl ResidentSessionEnvelope {
    /// Envelope for Prepare/Load quoting. Request/session components are not
    /// reserved here; they stay JIT behind the prepared topology.
    pub(crate) const fn activation_prepare() -> Self {
        Self {
            decoder_capacity: ResidentDecoderCapacity::None,
            active_slots: 1,
            max_sessions: 1,
            deferred_dynamic_session: true,
        }
    }

    #[cfg(test)]
    pub(crate) const fn test_default() -> Self {
        Self::activation_prepare()
    }

    #[cfg(test)]
    pub(crate) const fn test_cohere() -> Self {
        Self {
            decoder_capacity: ResidentDecoderCapacity::TokenPositions {
                self_attention: 0,
                cross_attention: 0,
            },
            active_slots: 1,
            max_sessions: 4,
            deferred_dynamic_session: false,
        }
    }

    fn validate(self) -> Result<(), ResidentTopologyError> {
        SessionFootprintSpec::new(self.decoder_capacity, self.active_slots, self.max_sessions)
            .validate()
            .map_err(ResidentTopologyError::InvalidSessionEnvelope)
    }
}

/// A proof-bearing component token emitted only by the descriptor-owned builder.
/// Owner keys accept this token instead of arbitrary component/path strings.
#[derive(Debug)]
pub(crate) struct VerifiedResidentComponent<'a> {
    spec: &'static ResidentComponentSpec,
    // Bind the token lifetime to the verified source.
    _verified_pack: &'a VerifiedPack,
}

impl<'a> VerifiedResidentComponent<'a> {
    pub(crate) fn spec(&self) -> &'static ResidentComponentSpec {
        self.spec
    }
}

/// Descriptor-owned semantic topology. No native bytes or platform branches
/// are present; the later backend adapter consumes the proof-bearing components.
pub(crate) struct ResidentTopology<'a> {
    architecture: &'static str,
    components: Vec<VerifiedResidentComponent<'a>>,
    dependency_order: Vec<&'static str>,
}

impl<'a> ResidentTopology<'a> {
    pub(crate) fn architecture(&self) -> &'static str {
        self.architecture
    }

    pub(crate) fn components(&self) -> &[VerifiedResidentComponent<'a>] {
        &self.components
    }

    pub(crate) fn dependency_order(&self) -> &[&'static str] {
        &self.dependency_order
    }
}

/// Mandatory resident footprint facet of one architecture descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResidentFootprintFacet {
    components: &'static [ResidentComponentSpec],
}

fn resolve_dependency_order(
    components: &[ResidentComponentSpec],
) -> Result<Vec<&'static str>, ResidentTopologyError> {
    let mut order = Vec::with_capacity(components.len());
    while order.len() < components.len() {
        let mut progressed = false;
        for component in components {
            if order.contains(&component.component()) {
                continue;
            }
            if component
                .dependencies()
                .iter()
                .all(|dependency| order.contains(dependency))
            {
                order.push(component.component());
                progressed = true;
            }
        }
        if !progressed {
            return Err(ResidentTopologyError::DependencyCycle);
        }
    }
    Ok(order)
}

fn validate_proof_preflight_identity(
    verified_pack: &VerifiedPack,
    preflight: &GgufRuntimeSourcePreflight,
) -> Result<(), ResidentTopologyError> {
    let verified_source = verified_pack.preflight().runtime_source();
    let supplied_source = preflight.runtime_source();
    if verified_source.strong_file_identity() != supplied_source.strong_file_identity() {
        return Err(ResidentTopologyError::GenerationMismatch);
    }
    if verified_source.content_id() != supplied_source.content_id() {
        return Err(ResidentTopologyError::ProofPreflightMismatch);
    }
    Ok(())
}

fn validate_session_envelope_for_component(
    envelope: &ResidentSessionEnvelope,
    component: SessionFootprintSpec,
) -> Result<(), ResidentTopologyError> {
    if envelope.decoder_capacity != component.decoder_capacity
        || envelope.active_slots != component.active_slots
        || envelope.max_sessions > component.max_sessions
    {
        return Err(ResidentTopologyError::SessionEnvelopeMismatch);
    }
    Ok(())
}

impl ResidentFootprintFacet {
    pub(super) const fn new(components: &'static [ResidentComponentSpec]) -> Self {
        Self { components }
    }

    pub(crate) fn components(&self) -> &'static [ResidentComponentSpec] {
        self.components
    }

    pub(crate) fn validate(self) -> Result<(), ResidentFootprintValidationError> {
        if self.components().is_empty() {
            return Err(ResidentFootprintValidationError::EmptyComponents);
        }
        for (index, component) in self.components.iter().enumerate() {
            if self.components[..index].iter().any(|previous| {
                previous.component == component.component && previous.variant == component.variant
            }) {
                return Err(ResidentFootprintValidationError::DuplicateComponent);
            }
            if component.component.is_empty() {
                return Err(ResidentFootprintValidationError::EmptyComponent);
            }
            if component.variant.is_empty() {
                return Err(ResidentFootprintValidationError::EmptyVariant);
            }
            if component.representations.is_empty() {
                return Err(ResidentFootprintValidationError::EmptyRepresentations);
            }
            if component.checkout.max_instances() == 0 {
                return Err(ResidentFootprintValidationError::ZeroCheckoutMaximum);
            }
            if component.checkout.is_serialized() && component.checkout.max_instances() != 1 {
                return Err(ResidentFootprintValidationError::SerializedCheckoutMustBeOne);
            }
            if let Some(session) = component.session() {
                session.validate()?;
            }
            for (dependency_index, dependency) in component.dependencies.iter().enumerate() {
                if *dependency == component.component {
                    return Err(ResidentFootprintValidationError::SelfDependency);
                }
                if component.dependencies[..dependency_index].contains(dependency) {
                    return Err(ResidentFootprintValidationError::DuplicateDependency);
                }
                if !self
                    .components
                    .iter()
                    .any(|candidate| candidate.component == *dependency)
                {
                    return Err(ResidentFootprintValidationError::MissingDependency);
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) const fn component_count(self) -> usize {
        self.components.len()
    }

    /// The only production construction seam for a resident topology.
    pub(super) fn build_topology<'a>(
        self,
        architecture: ResidentArchitectureId,
        inputs: &ResidentTopologyInputs<'a>,
    ) -> Result<ResidentTopology<'a>, ResidentTopologyError> {
        self.validate()
            .map_err(ResidentTopologyError::InvalidFacet)?;
        inputs.session.validate()?;
        validate_proof_preflight_identity(inputs.verified_pack, inputs.preflight)?;

        let dependency_order = resolve_dependency_order(self.components)?;
        let mut components = Vec::with_capacity(self.components.len());
        for spec in self.components {
            if let Some(component_session) = spec.session
                && !inputs.session.deferred_dynamic_session
            {
                validate_session_envelope_for_component(inputs.session, component_session)?;
            }
            components.push(VerifiedResidentComponent {
                spec,
                _verified_pack: inputs.verified_pack,
            });
        }
        Ok(ResidentTopology {
            architecture: architecture.as_str(),
            components,
            dependency_order,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResidentFootprintValidationError {
    EmptyComponents,
    EmptyComponent,
    EmptyVariant,
    DuplicateComponent,
    EmptyRepresentations,
    MissingDependency,
    DuplicateDependency,
    SelfDependency,
    ZeroCheckoutMaximum,
    SerializedCheckoutMustBeOne,
    ZeroSessionLimit,
    ActiveSlotsExceedSessions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResidentTopologyError {
    DependencyCycle,
    InvalidFacet(ResidentFootprintValidationError),
    InvalidSessionEnvelope(ResidentFootprintValidationError),
    GenerationMismatch,
    ProofPreflightMismatch,
    SessionEnvelopeMismatch,
}

const BOTH_BINDINGS: &[ResidentRepresentation] = &[
    ResidentRepresentation::HostImportedBinding,
    ResidentRepresentation::DeviceCopiedBinding,
];
const NO_DEPENDENCIES: &[&str] = &[];
const MODEL_BINDING_DEPENDENCY: &[&str] = &["model-binding"];
const EXECUTION_STATE_DEPENDENCY: &[&str] = &["execution-state"];
const DECODER_SESSION: SessionFootprintSpec = SessionFootprintSpec::new(
    ResidentDecoderCapacity::TokenPositions {
        self_attention: 0,
        cross_attention: 0,
    },
    1,
    4,
);
const STREAM_SESSION: SessionFootprintSpec =
    SessionFootprintSpec::new(ResidentDecoderCapacity::None, 1, 1);

const MODEL_BINDING: ResidentComponentSpec = ResidentComponentSpec::new(
    "model-binding",
    "v1",
    ResidentPhase::Prepare,
    ResidentLifetime::ExecutionScope,
    NO_DEPENDENCIES,
    BOTH_BINDINGS,
    ResidentCheckout::serialized(),
    None,
);
const EXECUTION_STATE: ResidentComponentSpec = ResidentComponentSpec::new(
    "execution-state",
    "v1",
    ResidentPhase::Execute,
    ResidentLifetime::ExecutionScope,
    MODEL_BINDING_DEPENDENCY,
    BOTH_BINDINGS,
    ResidentCheckout::bounded(2),
    None,
);
const DECODER_STATE: ResidentComponentSpec = ResidentComponentSpec::new(
    "decoder-state",
    "v1",
    ResidentPhase::Execute,
    ResidentLifetime::Session,
    EXECUTION_STATE_DEPENDENCY,
    BOTH_BINDINGS,
    ResidentCheckout::serialized(),
    Some(DECODER_SESSION),
);
const STREAM_STATE: ResidentComponentSpec = ResidentComponentSpec::new(
    "stream-state",
    "v1",
    ResidentPhase::Stream,
    ResidentLifetime::Session,
    EXECUTION_STATE_DEPENDENCY,
    BOTH_BINDINGS,
    ResidentCheckout::serialized(),
    Some(STREAM_SESSION),
);
const TEXT_STATE: ResidentComponentSpec = ResidentComponentSpec::new(
    "text-state",
    "v1",
    ResidentPhase::Execute,
    ResidentLifetime::Request,
    MODEL_BINDING_DEPENDENCY,
    BOTH_BINDINGS,
    ResidentCheckout::bounded(4),
    None,
);

// Descriptors select by actual retained state, not by decoder topology.
pub(super) const DECODER_STATE_FOOTPRINT: ResidentFootprintFacet =
    ResidentFootprintFacet::new(&[MODEL_BINDING, EXECUTION_STATE, DECODER_STATE]);
pub(super) const EXECUTION_STATE_FOOTPRINT: ResidentFootprintFacet =
    ResidentFootprintFacet::new(&[MODEL_BINDING, EXECUTION_STATE]);
pub(super) const TEXT_STATE_FOOTPRINT: ResidentFootprintFacet =
    ResidentFootprintFacet::new(&[MODEL_BINDING, EXECUTION_STATE, TEXT_STATE]);
pub(super) const STREAM_STATE_FOOTPRINT: ResidentFootprintFacet =
    ResidentFootprintFacet::new(&[MODEL_BINDING, EXECUTION_STATE, STREAM_STATE]);
/// Encoder-only test fixture footprint: model binding and execution state,
/// with no decoder or text state.
#[cfg(test)]
pub(crate) const OMNILINGUAL_LLM_FIXTURE_RESIDENT_FOOTPRINT: ResidentFootprintFacet =
    EXECUTION_STATE_FOOTPRINT;

#[cfg(test)]
pub(crate) const AUXILIARY_RESIDENT_FOOTPRINTS: &[(&str, ResidentFootprintFacet)] = {
    const STREAM_VAD_EMBEDDED: ResidentComponentSpec = ResidentComponentSpec::new(
        "embedded-model",
        "v1",
        ResidentPhase::Load,
        ResidentLifetime::ExecutionScope,
        NO_DEPENDENCIES,
        BOTH_BINDINGS,
        ResidentCheckout::serialized(),
        None,
    );
    const STREAM_VAD_EMBEDDED_DEPENDENCY: &[&str] = &["embedded-model"];
    const STREAM_VAD_HOST_SESSION: ResidentComponentSpec = ResidentComponentSpec::new(
        "host-session",
        "v1",
        ResidentPhase::Stream,
        ResidentLifetime::Session,
        STREAM_VAD_EMBEDDED_DEPENDENCY,
        BOTH_BINDINGS,
        ResidentCheckout::serialized(),
        Some(STREAM_SESSION),
    );
    const STREAM_VAD_ACCELERATED_ACTOR: ResidentComponentSpec = ResidentComponentSpec::new(
        "accelerated-actor",
        "v1",
        ResidentPhase::Stream,
        ResidentLifetime::ExecutionScope,
        STREAM_VAD_EMBEDDED_DEPENDENCY,
        BOTH_BINDINGS,
        ResidentCheckout::bounded(2),
        None,
    );
    const FIRERED_STREAM_VAD_RESIDENT_FOOTPRINT: ResidentFootprintFacet =
        ResidentFootprintFacet::new(&[
            STREAM_VAD_EMBEDDED,
            STREAM_VAD_HOST_SESSION,
            STREAM_VAD_ACCELERATED_ACTOR,
        ]);

    const FORCED_ALIGNER_PREPARED_ASSETS: ResidentComponentSpec = ResidentComponentSpec::new(
        "prepared-assets",
        "v1",
        ResidentPhase::Prepare,
        ResidentLifetime::ExecutionScope,
        NO_DEPENDENCIES,
        BOTH_BINDINGS,
        ResidentCheckout::serialized(),
        None,
    );
    const FORCED_ALIGNER_ASSETS_DEPENDENCY: &[&str] = &["prepared-assets"];
    const FORCED_ALIGNER_AUDIO_RUNTIME: ResidentComponentSpec = ResidentComponentSpec::new(
        "audio-runtime",
        "v1",
        ResidentPhase::Execute,
        ResidentLifetime::Request,
        FORCED_ALIGNER_ASSETS_DEPENDENCY,
        BOTH_BINDINGS,
        ResidentCheckout::bounded(4),
        None,
    );
    const FORCED_ALIGNER_DECODER_RUNTIME: ResidentComponentSpec = ResidentComponentSpec::new(
        "decoder-runtime",
        "v1",
        ResidentPhase::Execute,
        ResidentLifetime::Request,
        FORCED_ALIGNER_ASSETS_DEPENDENCY,
        BOTH_BINDINGS,
        ResidentCheckout::bounded(4),
        None,
    );
    const FORCED_ALIGNER_LOGITS_RUNTIME: ResidentComponentSpec = ResidentComponentSpec::new(
        "logits-runtime",
        "v1",
        ResidentPhase::Execute,
        ResidentLifetime::Request,
        FORCED_ALIGNER_ASSETS_DEPENDENCY,
        BOTH_BINDINGS,
        ResidentCheckout::bounded(4),
        None,
    );
    const QWEN_FORCED_ALIGNER_RESIDENT_FOOTPRINT: ResidentFootprintFacet =
        ResidentFootprintFacet::new(&[
            FORCED_ALIGNER_PREPARED_ASSETS,
            FORCED_ALIGNER_AUDIO_RUNTIME,
            FORCED_ALIGNER_DECODER_RUNTIME,
            FORCED_ALIGNER_LOGITS_RUNTIME,
        ]);

    &[
        ("firered-stream-vad", FIRERED_STREAM_VAD_RESIDENT_FOOTPRINT),
        ("redimnet2", EXECUTION_STATE_FOOTPRINT),
        ("pyannote-segmentation", EXECUTION_STATE_FOOTPRINT),
        ("diarizen-segmentation", EXECUTION_STATE_FOOTPRINT),
        (
            crate::diarize::nemotron::pack::FAMILY,
            EXECUTION_STATE_FOOTPRINT,
        ),
        ("firered-punc", EXECUTION_STATE_FOOTPRINT),
        (
            "qwen3-forced-aligner",
            QWEN_FORCED_ALIGNER_RESIDENT_FOOTPRINT,
        ),
    ]
};

#[cfg(test)]
pub(crate) const TEST_RESIDENT_FOOTPRINT: ResidentFootprintFacet =
    ResidentFootprintFacet::new(&[MODEL_BINDING, EXECUTION_STATE]);

/// Neutral decoder/session capacity identity. It is not a native-memory quote.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ResidentDecoderCapacity {
    None,
    TokenPositions {
        self_attention: usize,
        cross_attention: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cohere_footprint() -> ResidentFootprintFacet {
        crate::arch::OpenAsrArchitectureRegistry::with_builtins()
            .find_by_model_architecture(crate::arch::COHERE_TRANSCRIBE_GGML_ARCHITECTURE_ID)
            .expect("Cohere must be registered")
            .resident_footprint
    }

    #[test]
    fn proof_preflight_rejects_a_different_open_generation() {
        use std::collections::BTreeMap;

        let temp = tempfile::tempdir().expect("temp dir");
        let first_path = temp.path().join("first.gguf");
        let second_path = temp.path().join("second.gguf");
        crate::ggml_runtime::write_gguf_file_v0(&first_path, &BTreeMap::new(), &[])
            .expect("first GGUF");
        crate::ggml_runtime::write_gguf_file_v0(&second_path, &BTreeMap::new(), &[])
            .expect("second GGUF");
        let first = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&first_path)
            .expect("first preflight");
        let second =
            crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&second_path)
                .expect("second preflight");
        let verified =
            VerifiedPack::from_unverified_preflight_for_test(first, "whisper-encoder-decoder");

        assert_eq!(
            validate_proof_preflight_identity(&verified, &second),
            Err(ResidentTopologyError::GenerationMismatch)
        );
    }

    #[test]
    fn session_envelope_mismatch_fails_closed() {
        let bad = ResidentSessionEnvelope::test_default();
        assert_eq!(
            validate_session_envelope_for_component(&bad, DECODER_SESSION),
            Err(ResidentTopologyError::SessionEnvelopeMismatch)
        );
        let bad_capacity = ResidentSessionEnvelope {
            decoder_capacity: ResidentDecoderCapacity::None,
            ..ResidentSessionEnvelope::test_cohere()
        };
        assert_eq!(
            validate_session_envelope_for_component(&bad_capacity, DECODER_SESSION),
            Err(ResidentTopologyError::SessionEnvelopeMismatch)
        );
        let bad_active_slots = ResidentSessionEnvelope {
            active_slots: 2,
            ..ResidentSessionEnvelope::test_cohere()
        };
        assert_eq!(
            validate_session_envelope_for_component(&bad_active_slots, DECODER_SESSION),
            Err(ResidentTopologyError::SessionEnvelopeMismatch)
        );
    }

    #[test]
    fn facet_declares_alternatives_dependencies_and_session_shape() {
        let footprint = cohere_footprint();
        assert!(footprint.validate().is_ok());
        let decoder = footprint
            .components
            .iter()
            .find(|component| component.component == "decoder-state")
            .expect("decoder component");
        assert_eq!(decoder.dependencies, EXECUTION_STATE_DEPENDENCY);
        assert!(
            decoder
                .representations
                .contains(&ResidentRepresentation::HostImportedBinding)
        );
        assert!(
            decoder
                .representations
                .contains(&ResidentRepresentation::DeviceCopiedBinding)
        );
        let session = decoder.session.expect("decoder session");
        assert_eq!(session.active_slots, 1);
        assert_eq!(session.max_sessions, 4);
    }

    #[test]
    fn session_and_checkout_validation_fails_closed() {
        assert_eq!(
            SessionFootprintSpec::new(ResidentDecoderCapacity::None, 2, 1).validate(),
            Err(ResidentFootprintValidationError::ActiveSlotsExceedSessions)
        );
        assert_eq!(
            ResidentSessionEnvelope {
                active_slots: 0,
                ..ResidentSessionEnvelope::activation_prepare()
            }
            .validate(),
            Err(ResidentTopologyError::InvalidSessionEnvelope(
                ResidentFootprintValidationError::ZeroSessionLimit
            ))
        );
        const INVALID_SERIALIZED: ResidentComponentSpec = ResidentComponentSpec::new(
            "invalid",
            "v1",
            ResidentPhase::Prepare,
            ResidentLifetime::ExecutionScope,
            NO_DEPENDENCIES,
            BOTH_BINDINGS,
            ResidentCheckout::Serialized { max_instances: 2 },
            None,
        );
        assert_eq!(
            ResidentFootprintFacet::new(&[INVALID_SERIALIZED]).validate(),
            Err(ResidentFootprintValidationError::SerializedCheckoutMustBeOne)
        );
        const ZERO_CHECKOUT: ResidentComponentSpec = ResidentComponentSpec::new(
            "invalid",
            "v1",
            ResidentPhase::Prepare,
            ResidentLifetime::ExecutionScope,
            NO_DEPENDENCIES,
            BOTH_BINDINGS,
            ResidentCheckout::bounded(0),
            None,
        );
        assert_eq!(
            ResidentFootprintFacet::new(&[ZERO_CHECKOUT]).validate(),
            Err(ResidentFootprintValidationError::ZeroCheckoutMaximum)
        );
    }
}
