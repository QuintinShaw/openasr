//! Model-management endpoints (local list, default get/set, delete, import)
//! and installed-pack/default-pack resolution. Pure code-motion from `lib.rs`.

use std::time::{Duration, SystemTime};

use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};

use crate::*;

pub(crate) async fn local_models(
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<LocalModelsResponse>, ApiError> {
    blocking_request(move || {
        let home = distribution.openasr_home()?;
        let packs = list_installed_packs(&home).map_err(ApiError::Pull)?;
        let default_pull =
            resolve_default_pack(&home, distribution.catalog_source())?.map(|pack| pack.pull);
        Ok(Json(LocalModelsResponse {
            object: "list",
            data: packs
                .into_iter()
                .map(|pack| {
                    let is_default = default_pull.as_deref() == Some(pack.pull.as_str());
                    LocalModelResponse { pack, is_default }
                })
                .collect(),
        }))
    })
    .await
}

pub(crate) async fn default_model(
    State(runtime): State<ServerRuntime>,
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<DefaultModelResponse>, ApiError> {
    blocking_request(move || {
        let home = distribution.openasr_home()?;
        default_model_response_with_pending_snapshot(&runtime, || {
            match runtime.resolve_served_native_pack()? {
                Some(served) => default_model_response_from_served(&home, &served),
                None => default_model_response(
                    &home,
                    distribution.catalog_source(),
                    runtime.model_pack_path.served_pack_path().as_deref(),
                ),
            }
        })
        .map(Json)
    })
    .await
}

pub(crate) fn default_model_response_with_pending_snapshot(
    runtime: &ServerRuntime,
    resolve: impl FnOnce() -> Result<DefaultModelResponse, ApiError>,
) -> Result<DefaultModelResponse, ApiError> {
    // Idle activation publishes the new binding before clearing pending. Read
    // progress first: resolving/verifying a pack may overlap that publication.
    // Reading progress afterwards could pair the old pack with cleared pending
    // and falsely report that the requested switch has finished on the old model.
    // A stale pending marker is safe: the client polls again for the receipt.
    let pending = runtime
        .native_execution
        .remote_policy()
        .pending_idle_switch();
    let mut response = resolve()?;
    response.idle_switch_pending = pending;
    Ok(response)
}

pub(crate) async fn set_default_model(
    State(runtime): State<ServerRuntime>,
    Extension(distribution): Extension<DistributionContext>,
    Json(request): Json<SetDefaultRequest>,
) -> Result<Response, ApiError> {
    blocking_request(move || {
        let home = distribution.openasr_home()?;
        let pack =
            resolve_installed_pack_for_default(&home, distribution.catalog_source(), &request)?;
        let preference = request.quant_preference_for_pack(&pack);
        let target = crate::realtime::realtime_execution_target_preference(&home)?;
        if runtime.backend == BackendKind::Native && runtime.native_rebind_blocked() {
            runtime
                .native_execution
                .remote_policy()
                .request_idle_switch(pack.pull.clone());
            let body = default_model_response_with_idle_switch(
                &home,
                distribution.catalog_source(),
                runtime.model_pack_path.served_pack_path().as_deref(),
                Some(pack.pull),
            )?;
            return Ok((StatusCode::ACCEPTED, Json(body)).into_response());
        }
        runtime
            .native_execution
            .remote_policy()
            .cancel_idle_switch();
        activate_default_model_blocking(
            &runtime,
            &home,
            &pack,
            preference,
            target,
            DefaultModelActivationMode::PersistSelection,
        )?;

        Ok(Json(default_model_response_with_idle_switch(
            &home,
            distribution.catalog_source(),
            runtime.model_pack_path.served_pack_path().as_deref(),
            None,
        )?)
        .into_response())
    })
    .await
}

pub(crate) async fn cancel_idle_switch(
    State(runtime): State<ServerRuntime>,
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<DefaultModelResponse>, ApiError> {
    blocking_request(move || {
        runtime
            .native_execution
            .remote_policy()
            .cancel_idle_switch();
        let home = distribution.openasr_home()?;
        Ok(Json(default_model_response_with_idle_switch(
            &home,
            distribution.catalog_source(),
            runtime.model_pack_path.served_pack_path().as_deref(),
            None,
        )?))
    })
    .await
}

pub(crate) fn idle_switch_slot_is_clear(runtime: &ServerRuntime) -> bool {
    let policy = runtime.native_execution.remote_policy();
    !runtime.native_rebind_blocked() && policy.files_idle() && !policy.has_held_realtime()
}

/// Finish on the current blocking worker when it already owns teardown;
/// its caller observes the idle switch before the worker joins.
pub(crate) fn apply_or_schedule_idle_switch_blocking(
    runtime: ServerRuntime,
    distribution: DistributionContext,
) {
    if idle_switch_slot_is_clear(&runtime) {
        apply_pending_idle_switch_if_idle(&runtime, &distribution);
    } else {
        schedule_apply_pending_idle_switch_when_native_idle(runtime, distribution);
    }
}

/// Native realtime `join`/`detach_cancel` drop the command channel but leave
/// the model permit on the worker until it actually exits. Callers must not
/// apply on the next line after `drop(commands)`.
pub(crate) fn schedule_apply_pending_idle_switch_when_native_idle(
    runtime: ServerRuntime,
    distribution: DistributionContext,
) {
    if runtime
        .native_execution
        .remote_policy()
        .pending_idle_switch()
        .is_none()
    {
        return;
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        apply_pending_idle_switch_if_idle(&runtime, &distribution);
        return;
    };
    handle.spawn(async move {
        for _ in 0..500 {
            if runtime
                .native_execution
                .remote_policy()
                .pending_idle_switch()
                .is_none()
            {
                return;
            }
            if idle_switch_slot_is_clear(&runtime) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        if let Err(error) = blocking_request(move || {
            apply_pending_idle_switch_if_idle(&runtime, &distribution);
            Ok::<_, ApiError>(())
        })
        .await
        {
            eprintln!("openasr-server: idle model switch task failed: {error}");
        }
    });
}

pub(crate) fn apply_pending_idle_switch_if_idle(
    runtime: &ServerRuntime,
    distribution: &DistributionContext,
) {
    if !idle_switch_slot_is_clear(runtime) {
        return;
    }
    let policy = runtime.native_execution.remote_policy();
    let Some(pull) = policy.pending_idle_switch() else {
        return;
    };
    let Ok(home) = distribution.openasr_home() else {
        return;
    };
    let request = SetDefaultRequest {
        pull: Some(pull),
        id: None,
        quant: None,
    };
    let Ok(pack) =
        resolve_installed_pack_for_default(&home, distribution.catalog_source(), &request)
    else {
        return;
    };
    let preference = request.quant_preference_for_pack(&pack);
    let Ok(target) = crate::realtime::realtime_execution_target_preference(&home) else {
        return;
    };
    if activate_default_model_blocking(
        runtime,
        &home,
        &pack,
        preference,
        target,
        DefaultModelActivationMode::PersistSelection,
    )
    .is_ok()
    {
        runtime
            .native_execution
            .remote_policy()
            .cancel_idle_switch();
    }
}

pub(crate) use openasr_core::DefaultModelActivationMode;

pub(crate) fn activate_default_model_blocking(
    runtime: &ServerRuntime,
    home: &Path,
    pack: &InstalledPack,
    preference: QuantPreference,
    target: openasr_core::ExecutionTarget,
    mode: DefaultModelActivationMode,
) -> Result<openasr_core::DefaultModelActivationIdentity, ApiError> {
    let _activation_barrier = runtime.begin_native_activation()?;
    if runtime.backend == BackendKind::Native && runtime.native_rebind_blocked() {
        return Err(ApiError::Conflict(
            "Cannot change the default model while a native transcription or realtime session is running."
                .to_string(),
        ));
    }
    // Bridge the entire candidate transaction across verification, warmup,
    // durable commit, and live publication. The idle reaper serializes its
    // exclusive teardown claim against this guard, so it cannot evict the
    // candidate after attestation but before publication.
    let _activation_activity =
        (runtime.backend == BackendKind::Native).then(NativeActivityGuard::enter);

    #[cfg(any(test, feature = "test-support"))]
    runtime
        .model_pack_path
        .inject_activation_failure(ModelActivationFailpoint::PackVerification)?;
    let file_stamp = ServedPackFileStamp::read(&pack.path);
    let verified_pack = openasr_core::PackVerifier
        .verify_candidate(openasr_core::PackCandidate::new(pack.path.clone()))
        .map_err(|error| {
            ApiError::BadRequest(format!(
                "default model pack is not a verified activation pack: {error}"
            ))
        })?;
    #[cfg(any(test, feature = "test-support"))]
    runtime
        .model_pack_path
        .inject_activation_failure(ModelActivationFailpoint::CandidateResolution)?;
    let services = runtime.native_execution.execution_services();
    // The activation barrier and busy check above make the previous runtime
    // quiescent. Keep its served/durable identity for rollback, but release
    // idle allocations before planning and reserving a different pack: both
    // resident models need not fit simultaneously in the physical budget.
    let previous = runtime.model_pack_path.active_identity();
    if runtime.backend == BackendKind::Native
        && runtime.model_pack_path.served_snapshot().is_some()
        && previous
            .as_ref()
            .is_none_or(|active| active.pack_content_id() != verified_pack.content_id())
    {
        crate::idle_activity::bump_native_unload_generation();
        match previous {
            Some(previous) => {
                services.evict_prepared_runtime_content_id(previous.pack_content_id())
            }
            // A legacy binding has no attested content identity to target.
            None => services.unload_idle_native_model_runtime_caches(),
        }
        invalidate_cached_native_realtime_capabilities();
        openasr_core::stage_timing::log_detail_event(
            "default_activation",
            "stage=release_previous_idle_runtime",
        );
    }
    let mut resolved_activation = openasr_core::resolve_default_model_activation(
        services.as_ref(),
        &verified_pack,
        openasr_core::device::execution_policy::ExecutionIntent::from(target.clone()),
        pack.pull.clone(),
        pack.path.clone(),
    )
    .map_err(|reason| {
        ApiError::BadRequest(format!("default model activation plan failed: {reason}"))
    })?;
    let context = NativeActivationContext {
        runtime,
        home,
        pack,
        preference,
        target,
        mode,
        verified_pack: &verified_pack,
        verified_file: file_stamp.filter(|stamp| {
            ServedPackFileStamp::read(&pack.path) == Some(*stamp)
                && openasr_core::native_runtime_model_adapter_for_verified_pack(
                    verified_pack.clone(),
                )
                .is_some_and(|adapter| {
                    resolve_verified_native_runtime_model_identity(&adapter, None).is_ok()
                })
        }),
    };
    let mut attempted = std::collections::HashSet::new();
    let mut pin_lane = false;
    loop {
        let candidate = resolved_activation.facts().exact_lane().candidate();
        if !attempted.insert((candidate.device.route.cache_key(), candidate.placement)) {
            return Err(ApiError::BadRequest(
                "activation fallback repeated a policy lane".to_string(),
            ));
        }
        match context.try_candidate(&resolved_activation, pin_lane) {
            Ok(identity) => return Ok(identity),
            Err(NativeActivationAttemptError::Fatal(error)) => return Err(error),
            Err(NativeActivationAttemptError::ObservedFallback(snapshot)) => {
                // The failed transaction has rolled back. This completed
                // probe can select a policy candidate, never authorize commit.
                resolved_activation = resolved_activation
                    .resolve_observed_policy_fallback(services.as_ref(), &snapshot)
                    .map_err(ApiError::BadRequest)?
                    .ok_or_else(|| {
                        ApiError::BadRequest(
                            "activation probe did not match an allowed fallback plan".to_string(),
                        )
                    })?;
                pin_lane = true;
            }
        }
    }
}

#[derive(Debug)]
enum NativeActivationAttemptError {
    Fatal(ApiError),
    ObservedFallback(Box<openasr_core::NativeExecutionReceiptSnapshot>),
}

impl From<ApiError> for NativeActivationAttemptError {
    fn from(error: ApiError) -> Self {
        Self::Fatal(error)
    }
}

impl From<String> for NativeActivationAttemptError {
    fn from(error: String) -> Self {
        Self::Fatal(ApiError::BadRequest(error))
    }
}

struct NativeActivationContext<'a> {
    runtime: &'a ServerRuntime,
    home: &'a Path,
    pack: &'a InstalledPack,
    preference: QuantPreference,
    target: openasr_core::ExecutionTarget,
    mode: DefaultModelActivationMode,
    verified_pack: &'a openasr_core::VerifiedPack,
    verified_file: Option<ServedPackFileStamp>,
}

impl NativeActivationContext<'_> {
    fn try_candidate(
        &self,
        resolved_activation: &openasr_core::ResolvedDefaultModelActivation,
        pin_lane: bool,
    ) -> Result<openasr_core::DefaultModelActivationIdentity, NativeActivationAttemptError> {
        let runtime = self.runtime;
        let services = runtime.native_execution.execution_services();
        let facts = resolved_activation.facts();
        let identity = facts.identity();
        openasr_core::stage_timing::log_detail_event(
            "default_activation",
            format_args!(
                "stage=candidate provider={:?} placement={:?} pinned_lane={pin_lane}",
                facts.exact_lane().candidate().device.route.provider,
                facts.exact_lane().candidate().placement,
            ),
        );
        #[cfg(any(test, feature = "test-support"))]
        runtime
            .model_pack_path
            .inject_activation_failure(ModelActivationFailpoint::QuoteObservation)?;
        let quote = resolved_activation.quote().map_err(|reason| {
            ApiError::BadRequest(format!("default model activation quote failed: {reason}"))
        })?;
        #[cfg(any(test, feature = "test-support"))]
        runtime
            .model_pack_path
            .inject_activation_failure(ModelActivationFailpoint::BrokerReservation)?;
        let reservation = quote.reserve(services.as_ref()).map_err(|reason| {
            ApiError::BadRequest(format!("default model activation reserve failed: {reason}"))
        })?;
        #[cfg(any(test, feature = "test-support"))]
        runtime
            .model_pack_path
            .inject_activation_failure(ModelActivationFailpoint::NativeMaterialization)?;
        let guard = NativeActivationGuard::stage(runtime, identity, reservation);
        #[cfg(any(test, feature = "test-support"))]
        let injected = runtime
            .model_pack_path
            .selection_write_fault()
            .map(|fault| facts.with_write_fault_for_test(fault));
        #[cfg(any(test, feature = "test-support"))]
        let facts = injected.as_ref().unwrap_or(facts);
        let result = facts.attest_and_commit(
            self.home,
            self.pack,
            self.preference.clone(),
            self.mode,
            |facts| self.attest(facts, pin_lane, guard.reservation.context()),
        );
        guard.finish(result)?;

        #[cfg(any(test, feature = "test-support"))]
        runtime
            .model_pack_path
            .inject_activation_failure(ModelActivationFailpoint::DurableCommitBeforeLivePublish)?;

        // Durable V2 is the commit frontier. Live publication is the non-fallible
        // follow-up: it must not run before persist, and a failed persist must
        // leave the previous live path in place.
        runtime.publish_attested_native_model(identity.clone(), self.verified_file);
        Ok(identity.clone())
    }

    fn attest<'a>(
        &self,
        facts: &'a openasr_core::DefaultModelActivationFacts,
        pin_lane: bool,
        reservation_context: openasr_core::ActivationReservationContext,
    ) -> Result<&'a openasr_core::DefaultModelActivationIdentity, NativeActivationAttemptError>
    {
        let identity = facts.identity();
        let plan = facts.plan();
        let lane = facts.exact_lane();
        if self.verified_pack.content_id() != identity.pack_content_id()
            || self.verified_pack.path() != identity.path()
            || self.verified_pack.preflight().runtime_source().byte_len() != self.pack.size_bytes
            || plan.execution_intent()
                != &openasr_core::device::execution_policy::ExecutionIntent::from(
                    self.target.clone(),
                )
        {
            return Err("activation facts drifted before native attestation"
                .to_string()
                .into());
        }
        if self.runtime.backend != BackendKind::Native {
            return Ok(identity);
        }
        #[cfg(any(test, feature = "test-support"))]
        self.runtime
            .model_pack_path
            .inject_activation_failure(ModelActivationFailpoint::FirstComputeAttestation)?;
        // Warm up in the replacement generation so the worker TLS and resident
        // marker stay valid after publication.
        crate::idle_activity::advance_native_runtime_generation();
        let probe = crate::realtime::probe_native_activation_blocking(
            self.runtime.clone(),
            Some(crate::realtime::NativeWarmupTarget::attested(
                self.verified_pack.clone(),
                self.target.clone(),
                pin_lane.then(|| lane.clone()),
            )),
            Some(self.home.to_path_buf()),
            Some(reservation_context),
        )?;
        if let Some(snapshot) = probe {
            validate_native_activation_probe(snapshot, plan, lane)?;
        }
        #[cfg(any(test, feature = "test-support"))]
        self.runtime
            .model_pack_path
            .inject_activation_failure(ModelActivationFailpoint::Reconciliation)?;
        let services = self.runtime.native_execution.execution_services();
        let reconciliation = services
            .runtime_receipts()
            .reconcile_live_leases_quiescent(services.memory_broker());
        if !matches!(
            reconciliation,
            openasr_core::runtime_receipts::LeaseReceiptShadow::Matched
        ) {
            return Err(format!(
                "default model activation owner reconciliation failed: {reconciliation:?}"
            )
            .into());
        }
        Ok(identity)
    }
}

struct NativeActivationGuard<'a> {
    runtime: &'a ServerRuntime,
    identity: &'a openasr_core::DefaultModelActivationIdentity,
    previous_path: Option<PathBuf>,
    reservation: openasr_core::BrokerActivationReservation,
    armed: bool,
}

impl<'a> NativeActivationGuard<'a> {
    fn stage(
        runtime: &'a ServerRuntime,
        identity: &'a openasr_core::DefaultModelActivationIdentity,
        reservation: openasr_core::BrokerActivationReservation,
    ) -> Self {
        Self {
            runtime,
            identity,
            previous_path: runtime.model_pack_path.current(),
            reservation,
            armed: true,
        }
    }

    // Roll back a known rejection before releasing the reservation. On success
    // the durable selection already owns the candidate; never undo that commit.
    fn finish(
        mut self,
        result: Result<(), NativeActivationAttemptError>,
    ) -> Result<(), NativeActivationAttemptError> {
        self.armed = false;
        if result.is_err() {
            self.discard_candidate();
        }
        result
    }

    fn discard_candidate(&self) {
        if self.runtime.backend != BackendKind::Native {
            return;
        }
        let content_id = self.identity.pack_content_id();
        crate::idle_activity::forget_native_model_residency(
            &crate::idle_activity::NativeRuntimeResidencyKey::attested(content_id.to_string()),
        );
        if self.previous_path.as_deref() != Some(self.identity.path()) {
            self.runtime
                .native_execution
                .execution_services()
                .evict_prepared_runtime_content_id(content_id);
        }
    }
}

impl Drop for NativeActivationGuard<'_> {
    fn drop(&mut self) {
        // Unexpected abandonment (including unwind) cannot prove a clean rollback.
        if self.armed {
            self.discard_candidate();
            self.reservation.quarantine();
        }
    }
}

fn validate_native_activation_probe(
    snapshot: openasr_core::NativeExecutionReceiptSnapshot,
    plan: &openasr_core::DefaultModelActivationPlan,
    lane: &openasr_core::DefaultModelActivationLane,
) -> Result<(), NativeActivationAttemptError> {
    let candidate = lane.candidate();
    match snapshot.attest_activation(
        plan.pack_content_id(),
        plan.resolved_runtime(),
        candidate.device.route.provider,
        &candidate.device.route.stable_id,
        candidate.placement,
    ) {
        Ok(()) => Ok(()),
        Err(
            openasr_core::NativeExecutionAttestationError::RuntimePlanMismatch
            | openasr_core::NativeExecutionAttestationError::LaneMismatch,
        ) => {
            openasr_core::stage_timing::log_detail_event(
                "default_activation",
                "stage=probe result=observed_fallback",
            );
            Err(NativeActivationAttemptError::ObservedFallback(Box::new(
                snapshot,
            )))
        }
        Err(error) => Err(error.to_string().into()),
    }
}

pub(crate) async fn delete_model(
    State(runtime): State<ServerRuntime>,
    AxumPath(id): AxumPath<String>,
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<DeleteModelResponse>, ApiError> {
    blocking_request(move || {
        let home = distribution.openasr_home()?;
        let catalog = distribution
            .catalog_source()
            .map(|source| load_catalog_for_source(source, &home))
            .transpose()
            .map_err(ApiError::Catalog)?;
        let _activation_barrier = runtime.begin_native_activation()?;
        if runtime.backend == BackendKind::Native && runtime.native_rebind_blocked() {
            return Err(ApiError::Conflict(
            "Cannot delete a model while a native transcription or realtime session is running."
                .to_string(),
        ));
        }
        let (removed, cleared) = openasr_core::default_selection::uninstall(
            &home,
            &id,
            catalog.as_ref(),
            Some(distribution.native_execution_services.as_ref()),
        )?;
        if cleared {
            runtime.clear_active_native_model();
        }
        Ok(Json(DeleteModelResponse {
            deleted: removed.is_some(),
            pack: removed,
        }))
    })
    .await
}

pub(crate) async fn import_local_model(
    Extension(distribution): Extension<DistributionContext>,
    Json(request): Json<ImportLocalModelRequest>,
) -> Result<Json<ImportLocalModelResponse>, ApiError> {
    blocking_request(move || {
        let home = distribution.openasr_home()?;
        let path = resolve_local_pull_source_path(request.path)?;
        let catalog = load_catalog_for_optional_source(distribution.catalog_source(), &home)
            .map_err(ApiError::Catalog)?;
        let resolved =
            resolve_catalog_model_pack_from_path(&catalog, &path).map_err(ApiError::Pull)?;
        ensure_explicit_model_license_acceptance(&resolved, request.accept_license == Some(true))?;
        let mut progress = |_| {};
        let installed = install_catalog_model_pack_from_path_with_execution_services(
            &catalog,
            path,
            &home,
            Some(distribution.native_execution_services.as_ref()),
            &mut progress,
        )
        .map_err(ApiError::Pull)?;
        Ok(Json(ImportLocalModelResponse {
            object: "model.local_import",
            installed,
        }))
    })
    .await
}

pub(crate) fn matching_installed_pack(
    home: &Path,
    resolved: &ResolvedCatalogPull,
) -> Result<Option<InstalledPack>, PullError> {
    Ok(list_installed_packs(home)?.into_iter().find(|pack| {
        pack.pull == resolved.pull
            && pack.sha256 == resolved.sha256
            && pack.size_bytes == resolved.size_bytes
            && pack.hf_revision == resolved.hf_revision
    }))
}

// Default-model resolution/persistence is NOT reimplemented here: it is owned
// by `openasr_core::default_selection` (V2 is the sole authority, and an uninstalled
// default never silently substitutes a different installed pack). This module
// stays a thin delegate so the server, the CLI, and (eventually) the desktop
// shell all read the same resolver.

pub(crate) fn resolve_default_pack(
    home: &Path,
    catalog_source: Option<CatalogSource<'_>>,
) -> Result<Option<InstalledPack>, ApiError> {
    let catalog = catalog_source
        .map(|source| load_catalog_for_source(source, home))
        .transpose()
        .map_err(ApiError::Catalog)?;
    Ok(
        openasr_core::default_selection::resolve_with_catalog(home, catalog.as_ref())?
            .into_installed_pack(),
    )
}

pub(crate) fn default_model_response(
    home: &Path,
    catalog_source: Option<CatalogSource<'_>>,
    active_pack_path: Option<&Path>,
) -> Result<DefaultModelResponse, ApiError> {
    default_model_response_with_idle_switch(home, catalog_source, active_pack_path, None)
}

fn default_model_response_from_served(
    home: &Path,
    served: &crate::ServedNativePack,
) -> Result<DefaultModelResponse, ApiError> {
    let packs = list_installed_packs(home).map_err(ApiError::Pull)?;
    let pack = packs
        .into_iter()
        .find(|pack| pack.path == served.snapshot.path());
    if let Some(pack) = &pack {
        validate_installed_default_identity(served, pack)?;
    }
    Ok(DefaultModelResponse {
        object: "model.default",
        default_model: Some(pack.as_ref().map_or_else(
            || served.identity.model_id.clone(),
            |pack| pack.model_id.clone(),
        )),
        default_model_status: if pack.is_some() {
            "installed"
        } else {
            "not_installed"
        },
        default_pull: pack.as_ref().map(|pack| pack.pull.clone()),
        pack,
        activation: DefaultModelActivationState::Committed,
        idle_switch_pending: None,
    })
}

pub(crate) fn validate_installed_default_identity(
    served: &crate::ServedNativePack,
    pack: &InstalledPack,
) -> Result<(), ApiError> {
    // A published pack may carry a quant-qualified runtime metadata id.
    // Project its installed product identity only after matching this exact
    // verified generation and (when present) the live attestation digest.
    // Never recover identity from a newer durable selection or strip suffixes.
    let matches_verified_pack = served
        .adapter
        .verified_pack_matches_model_ref(&format!("{}:{}", pack.model_id, pack.quant))
        .map_err(|error| {
            ApiError::Backend(openasr_core::BackendError::NativeFailClosed {
                reason: format!(
                    "could not match installed default to verified served pack: {error}"
                ),
            })
        })?;
    let (verified_content_id, verified_size) = served
        .adapter
        .verified_pack_content_identity()
        .map_err(|error| {
            ApiError::Backend(openasr_core::BackendError::NativeFailClosed {
                reason: format!("could not resolve verified served content identity: {error}"),
            })
        })?;
    let matches_descriptor = verified_content_id == format!("sha256:{}", pack.sha256)
        && verified_size == pack.size_bytes;
    let matches_attestation = match served.snapshot.residency_key() {
        idle_activity::NativeRuntimeResidencyKey::AttestedContent(content_id) => {
            content_id == verified_content_id
        }
        idle_activity::NativeRuntimeResidencyKey::LegacyPath(_) => true,
    };
    if !matches_verified_pack || !matches_descriptor || !matches_attestation {
        return Err(ApiError::Backend(
            openasr_core::BackendError::NativeFailClosed {
                reason: "installed default descriptor does not match the verified served pack"
                    .to_string(),
            },
        ));
    }
    Ok(())
}

pub(crate) fn default_model_response_with_idle_switch(
    home: &Path,
    catalog_source: Option<CatalogSource<'_>>,
    active_pack_path: Option<&Path>,
    idle_switch_pending: Option<String>,
) -> Result<DefaultModelResponse, ApiError> {
    let mut response = default_model_response_inner(home, catalog_source, active_pack_path)?;
    response.idle_switch_pending = idle_switch_pending;
    Ok(response)
}

fn default_model_response_inner(
    home: &Path,
    catalog_source: Option<CatalogSource<'_>>,
    active_pack_path: Option<&Path>,
) -> Result<DefaultModelResponse, ApiError> {
    let catalog = catalog_source
        .map(|source| load_catalog_for_source(source, home))
        .transpose()
        .map_err(ApiError::Catalog)?;
    let resolution = openasr_core::default_selection::resolve_with_catalog(home, catalog.as_ref())?;
    let status = match &resolution {
        openasr_core::default_selection::DefaultModelResolution::Installed(_) => "installed",
        openasr_core::default_selection::DefaultModelResolution::NotInstalled(_) => "not_installed",
        openasr_core::default_selection::DefaultModelResolution::Unset => "unset",
    };
    let default_model = match &resolution {
        openasr_core::default_selection::DefaultModelResolution::Installed(pack) => {
            Some(pack.model_id.clone())
        }
        openasr_core::default_selection::DefaultModelResolution::NotInstalled(reference) => {
            Some(reference.clone())
        }
        openasr_core::default_selection::DefaultModelResolution::Unset => None,
    };
    let pack = resolution.into_installed_pack();
    let activation = if pack
        .as_ref()
        .is_some_and(|pack| active_pack_path == Some(pack.path.as_path()))
    {
        DefaultModelActivationState::Committed
    } else {
        DefaultModelActivationState::Unavailable
    };

    Ok(DefaultModelResponse {
        object: "model.default",
        default_model,
        default_model_status: status,
        default_pull: pack.as_ref().map(|pack| pack.pull.clone()),
        pack,
        activation,
        idle_switch_pending: None,
    })
}

pub(crate) fn select_launch_pack_from_list(
    packs: &[InstalledPack],
    reference: &str,
    preference: &QuantPreference,
    catalog: Option<&openasr_core::ModelCatalog>,
) -> Option<InstalledPack> {
    let request = LaunchPackRequest {
        model_ref: reference,
        preference,
        catalog,
        host_profile: host_quant_recommendation_profile(),
    };
    resolve_launch_pack(packs, &request)
        .ok()
        .map(|selection| selection.pack)
}

pub(crate) fn resolve_installed_pack_for_default(
    home: &Path,
    catalog_source: Option<CatalogSource<'_>>,
    request: &SetDefaultRequest,
) -> Result<InstalledPack, ApiError> {
    let reference = request.reference()?;
    if request.is_auto_request() {
        let packs = list_installed_packs(home).map_err(ApiError::Pull)?;
        let catalog = catalog_source
            .map(|source| load_catalog_for_source(source, home))
            .transpose()
            .map_err(ApiError::Catalog)?;
        if let Some(pack) = select_launch_pack_from_list(
            &packs,
            &reference,
            &QuantPreference::Auto,
            catalog.as_ref(),
        ) {
            return Ok(pack);
        }
    }
    find_installed_pack_reference(home, catalog_source, &reference)?
        .ok_or_else(|| ApiError::BadRequest(format!("Installed model pack not found: {reference}")))
}

fn unix_ms(time: SystemTime) -> u64 {
    time.duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[derive(Serialize)]
pub(crate) struct OperatorRunView {
    device_name: String,
    started_at_unix_ms: u64,
    duration_ms: u64,
    kind: String,
    success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error_type: Option<String>,
}

#[derive(Serialize)]
pub(crate) struct OperatorRunLogResponse {
    object: &'static str,
    data: Vec<OperatorRunView>,
}

pub(crate) async fn list_operator_runs(
    State(runtime): State<ServerRuntime>,
) -> Json<OperatorRunLogResponse> {
    let policy = runtime.native_execution.remote_policy();
    policy.prune_runs(SystemTime::now());
    Json(OperatorRunLogResponse {
        object: "runtime.runs",
        data: policy
            .run_records()
            .into_iter()
            .map(|record| OperatorRunView {
                device_name: record.device_name,
                started_at_unix_ms: unix_ms(record.started_at),
                duration_ms: record.duration.as_millis() as u64,
                kind: record.kind,
                success: record.success,
                error_type: record.error_type,
            })
            .collect(),
    })
}

pub(crate) async fn clear_operator_runs(State(runtime): State<ServerRuntime>) -> StatusCode {
    runtime.native_execution.remote_policy().clear_runs();
    StatusCode::NO_CONTENT
}

#[derive(Deserialize)]
pub(crate) struct CapabilityRequestBody {
    features: Vec<String>,
}

#[derive(Serialize)]
pub(crate) struct CapabilityRequestsResponse {
    object: &'static str,
    data: Vec<CapabilityIntent>,
}

pub(crate) async fn submit_capability_request(
    State(runtime): State<ServerRuntime>,
    Extension(auth): Extension<ServerAuth>,
    headers: HeaderMap,
    Json(body): Json<CapabilityRequestBody>,
) -> Result<(StatusCode, Json<CapabilityIntent>), ApiError> {
    let features: Vec<String> = body
        .features
        .into_iter()
        .map(|feature| feature.trim().to_string())
        .filter(|feature| !feature.is_empty())
        .collect();
    if features.is_empty() {
        return Err(ApiError::BadRequest(
            "Capability request requires at least one feature name.".to_string(),
        ));
    }
    let device_id = auth
        .read_pairing(&headers, ServerAuth::pairing_device_id_for_headers)
        .await?
        .unwrap_or_else(|| "operator".to_string());
    let intent = CapabilityIntent {
        device_id,
        features,
    };
    runtime
        .native_execution
        .remote_policy()
        .submit_capability(intent.clone());
    Ok((StatusCode::ACCEPTED, Json(intent)))
}

pub(crate) async fn list_capability_requests(
    State(runtime): State<ServerRuntime>,
) -> Json<CapabilityRequestsResponse> {
    Json(CapabilityRequestsResponse {
        object: "capabilities.requests",
        data: runtime
            .native_execution
            .remote_policy()
            .pending_capabilities(),
    })
}

#[derive(Serialize)]
pub(crate) struct CapabilityApproval {
    request: CapabilityIntent,
    pulls: Vec<PullJobSnapshot>,
}

pub(crate) async fn approve_capability_request(
    State(runtime): State<ServerRuntime>,
    Extension(distribution): Extension<DistributionContext>,
) -> Result<Json<CapabilityApproval>, ApiError> {
    let intent = runtime
        .native_execution
        .remote_policy()
        .approve_next_capability()
        .ok_or_else(|| ApiError::NotFound("No pending capability requests.".to_string()))?;
    let mut pulls = Vec::new();
    for feature in &intent.features {
        let Some(reference) = recommended_catalog_id_for_feature(feature) else {
            return Err(ApiError::BadRequest(format!(
                "No recommended install for capability '{feature}'."
            )));
        };
        let (_status, snapshot) = queue_catalog_pull(
            distribution.clone(),
            reference.to_string(),
            None,
            None,
            None,
            true,
        )
        .await?;
        pulls.push(snapshot);
    }
    Ok(Json(CapabilityApproval {
        request: intent,
        pulls,
    }))
}

pub(crate) fn find_installed_pack_reference(
    home: &Path,
    catalog_source: Option<CatalogSource<'_>>,
    reference: &str,
) -> Result<Option<InstalledPack>, ApiError> {
    let packs = list_installed_packs(home).map_err(ApiError::Pull)?;
    if let Some(pack) =
        resolve_installed_pack_reference(&packs, reference).map_err(ApiError::Pull)?
    {
        return Ok(Some(pack));
    }
    let Some(catalog_source) = catalog_source else {
        return Ok(None);
    };
    let catalog = load_catalog_for_source(catalog_source, home).map_err(ApiError::Catalog)?;
    resolve_installed_pack_reference_with_catalog(&packs, &catalog, reference)
        .map_err(ApiError::Pull)
}

#[cfg(test)]
pub(crate) fn persist_default_pack(
    home: &Path,
    pack: &InstalledPack,
    quant_preference: QuantPreference,
) -> Result<openasr_core::default_selection::DefaultSelectionCommitOutcome, ApiError> {
    Ok(openasr_core::default_selection::persist_detailed(
        home,
        pack,
        quant_preference,
    )?)
}
