//! Default-model activation facts and the attestation-gated durable commit.

use crate::default_selection::{self, DefaultModelResolution, DefaultSelectionCommitOutcome};
use crate::device::execution_policy::ExecutionCandidate;
use crate::ggml_runtime::{GgmlDecodeOutputPlan, GgmlDecodeReuseMode, ResolvedFamilyRuntimeInput};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DefaultModelResidentComponentPlan {
    pub(crate) component: &'static str,
    pub(crate) variant: &'static str,
    pub(crate) phase: crate::arch::runtime_footprint::ResidentPhase,
    pub(crate) lifetime: crate::arch::runtime_footprint::ResidentLifetime,
    pub(crate) dependencies: Vec<&'static str>,
    pub(crate) representations: Vec<crate::arch::runtime_footprint::ResidentRepresentation>,
    pub(crate) checkout: crate::arch::runtime_footprint::ResidentCheckout,
    pub(crate) placement: crate::arch::runtime_footprint::ResidentPlacementVariant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DefaultModelResidentTopologyPlan {
    pub(crate) architecture: &'static str,
    pub(crate) components: Vec<DefaultModelResidentComponentPlan>,
    pub(crate) dependency_order: Vec<&'static str>,
}

/// Immutable semantic execution plan resolved from the verified pack and the
/// exact policy candidate before any owner is materialized.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultModelActivationPlan {
    path: std::path::PathBuf,
    pack_content_id: String,
    architecture_id: String,
    execution_intent: crate::device::execution_policy::ExecutionIntent,
    resolved_runtime: ResolvedFamilyRuntimeInput,
    resident_topology: DefaultModelResidentTopologyPlan,
}

impl DefaultModelActivationPlan {
    pub(crate) fn new(
        path: std::path::PathBuf,
        pack_content_id: String,
        architecture_id: String,
        execution_intent: crate::device::execution_policy::ExecutionIntent,
        resolved_runtime: ResolvedFamilyRuntimeInput,
        resident_topology: DefaultModelResidentTopologyPlan,
    ) -> Self {
        Self {
            path,
            pack_content_id,
            architecture_id,
            execution_intent,
            resolved_runtime,
            resident_topology,
        }
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    pub fn pack_content_id(&self) -> &str {
        &self.pack_content_id
    }

    pub fn architecture_id(&self) -> &str {
        &self.architecture_id
    }

    pub fn execution_intent(&self) -> &crate::device::execution_policy::ExecutionIntent {
        &self.execution_intent
    }

    pub fn resolved_runtime(&self) -> ResolvedFamilyRuntimeInput {
        self.resolved_runtime
    }

    pub fn output_plan(&self) -> GgmlDecodeOutputPlan {
        self.resolved_runtime.output_plan()
    }

    pub fn reuse_mode(&self) -> GgmlDecodeReuseMode {
        self.resolved_runtime.reuse_mode()
    }

    pub fn matches_identity(&self, identity: &DefaultModelActivationIdentity) -> bool {
        self.path == identity.path
            && self.pack_content_id == identity.pack_content_id
            && self.architecture_id == identity.architecture_id
            && self.execution_intent == identity.execution_intent
            && self.output_plan() == identity.output_plan
            && self.reuse_mode() == identity.reuse_mode
            && self.resident_topology == identity.resident_topology
    }

    pub(crate) fn resident_topology(&self) -> &DefaultModelResidentTopologyPlan {
        &self.resident_topology
    }
}

/// Exact physical execution candidate selected for this activation attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultModelActivationLane {
    candidate: ExecutionCandidate,
}

impl DefaultModelActivationLane {
    pub fn new(candidate: ExecutionCandidate) -> Self {
        Self { candidate }
    }

    pub const fn candidate(&self) -> &ExecutionCandidate {
        &self.candidate
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultModelActivationIdentity {
    pull: String,
    path: std::path::PathBuf,
    pack_content_id: String,
    architecture_id: String,
    execution_intent: crate::device::execution_policy::ExecutionIntent,
    candidate: ExecutionCandidate,
    output_plan: GgmlDecodeOutputPlan,
    reuse_mode: GgmlDecodeReuseMode,
    resident_topology: DefaultModelResidentTopologyPlan,
}

impl DefaultModelActivationIdentity {
    pub(crate) fn new(
        pull: String,
        path: std::path::PathBuf,
        pack_content_id: String,
        architecture_id: String,
        execution_intent: crate::device::execution_policy::ExecutionIntent,
        candidate: ExecutionCandidate,
        output_plan: GgmlDecodeOutputPlan,
        reuse_mode: GgmlDecodeReuseMode,
        resident_topology: DefaultModelResidentTopologyPlan,
    ) -> Self {
        Self {
            pull,
            path,
            pack_content_id,
            architecture_id,
            execution_intent,
            candidate,
            output_plan,
            reuse_mode,
            resident_topology,
        }
    }

    pub fn pull(&self) -> &str {
        &self.pull
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    pub fn pack_content_id(&self) -> &str {
        &self.pack_content_id
    }

    pub fn architecture_id(&self) -> &str {
        &self.architecture_id
    }

    pub fn execution_intent(&self) -> &crate::device::execution_policy::ExecutionIntent {
        &self.execution_intent
    }

    pub const fn candidate(&self) -> &ExecutionCandidate {
        &self.candidate
    }

    pub const fn output_plan(&self) -> GgmlDecodeOutputPlan {
        self.output_plan
    }

    pub const fn reuse_mode(&self) -> GgmlDecodeReuseMode {
        self.reuse_mode
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefaultModelActivationFacts {
    plan: DefaultModelActivationPlan,
    exact_lane: DefaultModelActivationLane,
    identity: DefaultModelActivationIdentity,
    #[cfg(any(test, feature = "testing"))]
    write_fault: Option<default_selection::DefaultSelectionWriteFault>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefaultModelActivationMode {
    PersistSelection,
    ReconcileDurableSelection {
        expected_generation: u64,
    },
    ReactivateDurableSelection,
    /// Attest the launch pack without reading or writing the durable default.
    AttestLaunchPack,
}

impl DefaultModelActivationFacts {
    pub(crate) const fn new(
        plan: DefaultModelActivationPlan,
        exact_lane: DefaultModelActivationLane,
        identity: DefaultModelActivationIdentity,
    ) -> Self {
        Self {
            plan,
            exact_lane,
            identity,
            #[cfg(any(test, feature = "testing"))]
            write_fault: None,
        }
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn with_write_fault_for_test(
        &self,
        fault: default_selection::DefaultSelectionWriteFault,
    ) -> Self {
        Self {
            write_fault: Some(fault),
            ..self.clone()
        }
    }

    pub const fn plan(&self) -> &DefaultModelActivationPlan {
        &self.plan
    }

    pub const fn exact_lane(&self) -> &DefaultModelActivationLane {
        &self.exact_lane
    }

    pub const fn identity(&self) -> &DefaultModelActivationIdentity {
        &self.identity
    }

    /// The host must attest this exact plan and lane before any durable change.
    /// Preserve its typed failure so an observed fallback can start a fresh attempt.
    pub fn attest_and_commit<'a, E: From<String>>(
        &'a self,
        home: &std::path::Path,
        pack: &crate::InstalledPack,
        preference: crate::QuantPreference,
        mode: DefaultModelActivationMode,
        attest: impl FnOnce(&'a Self) -> Result<&'a DefaultModelActivationIdentity, E>,
    ) -> Result<(), E> {
        if !self.plan.matches_identity(&self.identity)
            || self.exact_lane.candidate() != self.identity.candidate()
            || pack.pull != self.identity.pull
            || pack.path != self.identity.path
            || !self
                .identity
                .pack_content_id()
                .strip_prefix("sha256:")
                .is_some_and(|digest| digest.eq_ignore_ascii_case(&pack.sha256))
        {
            return Err("activation attestation contract identity mismatch"
                .to_string()
                .into());
        }
        if attest(self)? != self.identity() {
            return Err("activation attestation evidence identity mismatch"
                .to_string()
                .into());
        }
        self.publish(home, pack, preference, mode)
            .map_err(|source| format!("default model was not committed: {source}").into())
    }

    fn publish(
        &self,
        home: &std::path::Path,
        pack: &crate::InstalledPack,
        preference: crate::QuantPreference,
        mode: DefaultModelActivationMode,
    ) -> Result<(), String> {
        let expected_generation = match mode {
            DefaultModelActivationMode::AttestLaunchPack => return Ok(()),
            DefaultModelActivationMode::ReactivateDurableSelection => {
                let durable = default_selection::read_active_model_selection_v2(home)
                    .map_err(|error| error.to_string())?;
                let durable_matches_plan = durable.as_ref().is_some_and(|record| {
                    record
                        .architecture_id
                        .as_deref()
                        .is_none_or(|architecture| architecture == self.plan.architecture_id())
                        && default_selection::execution_intent_from_v2_wire(
                            &record.execution_intent,
                        )
                        .is_ok_and(|intent| &intent == self.plan.execution_intent())
                });
                return match default_selection::resolve_with_catalog(home, None) {
                    Ok(DefaultModelResolution::Installed(installed))
                        if installed.path == pack.path
                            && installed.sha256.eq_ignore_ascii_case(&pack.sha256)
                            && installed.size_bytes == pack.size_bytes
                            && durable_matches_plan =>
                    {
                        Ok(())
                    }
                    Ok(_) => Err(
                        "durable default selection changed during startup reactivation".to_string(),
                    ),
                    Err(error) => Err(error.to_string()),
                };
            }
            DefaultModelActivationMode::PersistSelection => None,
            DefaultModelActivationMode::ReconcileDurableSelection {
                expected_generation,
            } => Some(expected_generation),
        };
        match default_selection::persist_activation_detailed_if_generation(
            home,
            pack,
            preference,
            self.plan.architecture_id(),
            self.plan.execution_intent(),
            #[cfg(any(test, feature = "testing"))]
            self.write_fault,
            expected_generation,
        ) {
            Ok(DefaultSelectionCommitOutcome::NotCommitted { reason }) => Err(reason),
            Ok(_) => Ok(()),
            Err(error) => Err(error.to_string()),
        }
    }
}
