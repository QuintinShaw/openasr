#[cfg(test)]
use super::Cell;
#[cfg(test)]
use super::RefCell;
use super::backend::{
    attest_runner_execution_identity, backend_memory_identity, mark_backend_poisoned_sticky,
};
#[cfg(test)]
use super::ggml_graph_capture_allowed;
use super::lifecycle::{GgmlGraphLifecycleState, GgmlNativeGraphObservationPhase};
use super::memory::{
    GgmlBackendBufferGuard, GgmlGraphAllocatorGuard, bind_ctx_tensors_grow_to_fit,
    memory_admission_error, memory_admission_failure, record_capacity_failure, record_device_lost,
};
use super::scheduler::{
    GgmlBackendPrivateLeaseOwner, filter_scheduler_engine_request_batches,
    filter_scheduler_request_batches, quote_scheduler_groups,
};
use super::{
    AllocationLifetime, Arc, BTreeMap, BackendFailureDisposition, BackendMemoryAbi,
    BackendMemoryAbiError, BackendReleaseProof, BackendTerminalIdentity, BackendTerminalOutcome,
    BackendTerminalStatusClass, F32_WIDTH_BYTES, GgmlCpuGraphBuilder, GgmlCpuGraphError,
    GgmlCpuTensor, HashSet, I32_WIDTH_BYTES, MemoryDomainKey, NativeBackendPrivateMemoryError,
    NativeMemoryAdmissionError, NativeMemoryAdmissionPlan, NativeMemoryClaimSemantics,
    NativeOwnerAttachedMemoryError, NativeQuotedBackendGroup, NativeRequestClass, NonNull,
    Ordering, PhaseSet, Rc, SchedulerMemoryPlan, c_int, c_void, ffi,
    ggml_graph_set_capture_allowed,
};

impl<'a> GgmlCpuGraphBuilder<'a> {
    pub(crate) fn prepare_outputs_for_upload(
        &mut self,
        outputs: &[GgmlCpuTensor<'a>],
    ) -> Result<(), GgmlCpuGraphError> {
        self.prepare_outputs_for_upload_with_cpu_step_reuse(outputs, true)
    }

    /// Prepare a one-shot graph through the scheduler/direct liveness
    /// allocator even on plain CPU. This deliberately bypasses the CPU
    /// grow-to-fit step pool, whose declaration-sized arena is appropriate for
    /// repeated one-token decode but wasteful for a single wide prefill.
    pub(crate) fn prepare_one_shot_outputs_for_upload(
        &mut self,
        outputs: &[GgmlCpuTensor<'a>],
    ) -> Result<(), GgmlCpuGraphError> {
        self.prepare_outputs_for_upload_with_cpu_step_reuse(outputs, false)
    }

    fn prepare_outputs_for_upload_with_cpu_step_reuse(
        &mut self,
        outputs: &[GgmlCpuTensor<'a>],
        reuse_cpu_step_buffer: bool,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if self.prepared_graph.is_some() {
            return Ok(());
        }
        let graph = self.build_forward_graph(outputs)?;
        if self.scheduler.is_some() {
            self.allocate_scheduler_graph(graph)?;
        } else if reuse_cpu_step_buffer && self.step_buffer_pool.is_some() {
            // Preserve the CPU per-step grow-to-fit pool. A one-shot gallocr
            // would save bytes for this graph but would also allocate and free
            // a backend buffer on every decoder step.
            self.ensure_backend_buffer()?;
        } else {
            self.allocate_direct_graph(graph)?;
        }
        self.prepared_graph = Some(graph);
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.ensure_prepared();
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn prepared_graph_capture_allowed_for_test(&self) -> Option<bool> {
        self.prepared_graph
            .map(|graph| unsafe { ggml_graph_capture_allowed(graph.as_ptr()) })
    }

    pub(crate) fn prepare_side_effects_for_upload(&mut self) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if self.prepared_graph.is_some() {
            return Ok(());
        }
        if self.side_effect_roots.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "at least one side-effect root is required",
            });
        }
        let graph = self.build_forward_graph(&[])?;
        if self.scheduler.is_some() {
            self.allocate_scheduler_graph(graph)?;
        } else {
            self.ensure_backend_buffer()?;
        }
        self.prepared_graph = Some(graph);
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.ensure_prepared();
        }
        Ok(())
    }

    /// Bytes reserved by the direct graph liveness allocator after
    /// [`Self::prepare_outputs_for_upload`]. Scheduler-backed graphs own their
    /// allocation plan separately and therefore return `None` here.
    pub(crate) fn prepared_direct_graph_allocation_bytes(&self) -> Option<u64> {
        self.graph_allocator
            .as_ref()
            .map(GgmlGraphAllocatorGuard::requested_bytes)
    }

    /// Rebind this prepared persistent graph after another graph temporarily
    /// used the shared scheduler. Scheduler allocations are graph-specific, so
    /// a persistent graph must become the active allocation again before its
    /// next compute.
    pub(crate) fn restore_prepared_graph_allocation(&mut self) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        let (Some(_scheduler), Some(graph)) = (self.scheduler, self.prepared_graph) else {
            return Ok(());
        };
        self.ensure_scheduler_graph_active(graph)
    }

    /// A ggml scheduler owns one graph-specific tensor allocation at a time.
    /// Multiple persistent sessions may intentionally share one runner, so the
    /// graph that was prepared first must be rebound after a sibling graph (or
    /// a transient graph) becomes active. The shared scheduler owner is the
    /// only layer that can observe switches across builders.
    fn ensure_scheduler_graph_active(
        &mut self,
        graph: NonNull<c_void>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if let Some(budget) = &self.cpu_threads {
            budget.apply_for_compute()?;
        }
        let Some(memory_owner) = &self.scheduler_memory_owner else {
            return Ok(());
        };
        let graph_address = graph.as_ptr() as usize;
        // GGML sizes CPU graph-private workspace from the thread count. A
        // larger budget needs a fresh admission even for the same graph.
        if memory_owner.active_graph_address.get() == Some(graph_address)
            && self
                .cpu_threads
                .as_ref()
                .is_none_or(|budget| budget.applied.get() <= self.scheduler_planned_threads)
        {
            return Ok(());
        }
        self.allocate_scheduler_graph(graph)
    }

    /// Allocates one scheduler graph through ggml's frozen measurement plan.
    /// GRAPH_PRIVATE high-water memory is admitted first and attached to all
    /// backend owners it spans. Scheduler BUFFER/TRANSFER memory is then
    /// re-quoted against fresh post-private stats and committed atomically with
    /// the native plan. No production path may fall through to ggml's implicit
    /// `sched_alloc_graph` without the process broker.
    fn allocate_scheduler_graph(
        &mut self,
        graph: NonNull<c_void>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        let scheduler = self
            .scheduler
            .expect("scheduler graph allocation requires a scheduler");
        let memory_owner = self
            .scheduler_memory_owner
            .clone()
            .expect("scheduler raw pointer and memory owner are installed together");
        // From this point onward a failed plan/commit cannot prove that the
        // previously active graph is still bound. A conservative miss only
        // triggers a later rebind; a false hit would reuse dangling buffers.
        memory_owner.active_graph_address.set(None);
        if let Some(budget) = &self.cpu_threads {
            budget.apply_for_compute()?;
            self.scheduler_planned_threads = budget.applied.get();
        }

        let plan = match unsafe { SchedulerMemoryPlan::create(scheduler.as_ptr(), graph.as_ptr()) }
        {
            Ok(plan) => plan,
            Err(source) => {
                return Err(self.scheduler_plan_error(
                    "scheduler-plan/create",
                    source,
                    None,
                    false,
                ));
            }
        };
        let batches = plan.requests_by_backend().map_err(|source| {
            memory_admission_failure("scheduler-plan/describe", source.to_string())
        })?;
        if let Some(request) = batches
            .iter()
            .flat_map(|(_, requests)| requests)
            .find(|request| {
                !matches!(
                    request.kind,
                    ffi::GGML_BACKEND_MEMORY_REQUEST_BUFFER
                        | ffi::GGML_BACKEND_MEMORY_REQUEST_GRAPH_PRIVATE
                        | ffi::GGML_BACKEND_MEMORY_REQUEST_TRANSFER
                )
            })
        {
            return Err(memory_admission_failure(
                "scheduler-plan/describe",
                format!("unsupported scheduler memory request kind {}", request.kind),
            ));
        }

        let Some(broker) =
            crate::models::native_execution_services::current_native_execution_memory_broker()
        else {
            #[cfg(test)]
            {
                let terminal_identity = self.scheduler_terminal_identity(None);
                let committed = plan.commit(terminal_identity).map_err(|error| {
                    let outcome = error.outcome();
                    let requires_quarantine = error.requires_quarantine();
                    self.scheduler_plan_error(
                        "scheduler-plan/test-direct-commit",
                        error.into_source(),
                        Some(outcome),
                        requires_quarantine,
                    )
                });
                if committed.is_ok() {
                    memory_owner
                        .active_graph_address
                        .set(Some(graph.as_ptr() as usize));
                    if let Some(lifetime) = &mut self.scheduler_graph_lifetime {
                        lifetime.graph = Some(graph);
                    }
                }
                return committed;
            }
            #[cfg(not(test))]
            {
                return Err(memory_admission_failure(
                    "scheduler-plan/broker",
                    "process-wide native execution memory broker is not installed",
                ));
            }
        };
        let private_batches = filter_scheduler_request_batches(
            &batches,
            ffi::GGML_BACKEND_MEMORY_REQUEST_GRAPH_PRIVATE,
        );
        let engine_batches = filter_scheduler_engine_request_batches(&batches);
        let mut private_owners = Vec::with_capacity(private_batches.len());
        for (backend, _) in &private_batches {
            let owner = memory_owner
                .backend_private_leases
                .get(&(*backend as usize))
                .cloned()
                .ok_or_else(|| {
                    memory_admission_failure(
                        "scheduler-private/owner",
                        format!(
                            "scheduler plan named unknown backend owner 0x{:x}",
                            *backend as usize
                        ),
                    )
                })?;
            if !private_owners
                .iter()
                .any(|existing: &GgmlBackendPrivateLeaseOwner| Rc::ptr_eq(existing, &owner))
            {
                private_owners.push(owner);
            }
        }

        // Quote both ownership classes before any native mutation, then admit
        // their combined physical-domain footprint once. The broker returns
        // separate child batches so backend-private and scheduler-owned bytes
        // retain their true owner lifetimes without a check-then-act gap.
        // GRAPH_PRIVATE high-water already attached to the cached backend must
        // not be re-admitted when a later graph is rebound onto the same
        // backends; that would accumulate live receipt owners until unload.
        let reuse_backend_private = !private_owners.is_empty()
            && private_owners
                .iter()
                .all(|owner| !owner.borrow().is_empty());
        if reuse_backend_private {
            for owner in &private_owners {
                if let Some(lease) = owner.borrow().last().cloned()
                    && !lease.is_pending()
                {
                    lease.record_receipt_reuse();
                }
            }
        }
        let mut partition_kinds = Vec::new();
        let mut partition_plans = Vec::new();
        if !private_batches.is_empty() && !reuse_backend_private {
            partition_kinds.push(NativeRequestClass::BackendPrivate);
            partition_plans.push(
                NativeMemoryAdmissionPlan::from_groups(quote_scheduler_groups(
                    "scheduler-private",
                    &private_batches,
                )?)
                .map_err(|source| memory_admission_error("scheduler-private", source))?,
            );
        }
        if !engine_batches.is_empty() {
            partition_kinds.push(NativeRequestClass::EngineOwned);
            partition_plans.push(
                NativeMemoryAdmissionPlan::from_groups(quote_scheduler_groups(
                    "scheduler-engine",
                    &engine_batches,
                )?)
                .map_err(|source| memory_admission_error("scheduler-engine", source))?,
            );
        }
        let cohort_id =
            crate::models::native_execution_services::current_memory_reservation_cohort_id();
        let transactions =
            NativeMemoryAdmissionPlan::try_reserve_partitioned(partition_plans, &broker, cohort_id)
                .map_err(|source| memory_admission_error("scheduler-candidate", source))?;
        let terminal_identity = self.scheduler_terminal_identity(Some(
            transactions
                .iter()
                .flat_map(|transaction| transaction.reservation_requests())
                .map(|request| request.domain.clone())
                .collect(),
        ));
        let mut private_transaction = None;
        let mut engine_transaction = None;
        for (kind, transaction) in partition_kinds.into_iter().zip(transactions) {
            match kind {
                NativeRequestClass::BackendPrivate => private_transaction = Some(transaction),
                NativeRequestClass::EngineOwned => engine_transaction = Some(transaction),
            }
        }

        // Both child capacities are already reserved, so backend-private native
        // reserve may now establish exact CPU workspace (or validate a deferred
        // Vulkan/CUDA provisional gate) without risking a later engine admission
        // failure. Its owner lease is attached before any subsequent mutation.
        let mut private_lease = None;
        if let Some(transaction) = private_transaction {
            let provisional = transaction.requires_reconciliation();
            let lease = match transaction
                .reserve_backend_private_deferred(terminal_identity.clone())
            {
                Ok(lease) => lease,
                Err(NativeBackendPrivateMemoryError::PrivateReserve {
                    source, outcome, ..
                }) => {
                    let requires_quarantine =
                        outcome.disposition() == BackendFailureDisposition::Quarantine;
                    return Err(self.scheduler_plan_error(
                        "scheduler-private/reserve",
                        source,
                        Some(outcome),
                        requires_quarantine,
                    ));
                }
                Err(source) => {
                    return Err(memory_admission_failure(
                        "scheduler-private/reserve",
                        source.to_string(),
                    ));
                }
            };
            for owner in &private_owners {
                owner.borrow_mut().push(lease.clone());
            }
            memory_owner
                .scheduler_private_leases
                .borrow_mut()
                .push(lease.clone());
            if provisional {
                // Preserve any private growth performed by the transactional
                // hook before the scheduler sibling changes the same device
                // counters. Current Vulkan/CUDA hooks are validation-only,
                // but this keeps the ABI contract correct for future providers.
                if let Err(source) = lease.checkpoint_private_growth() {
                    self.poison_scheduler_after_allocation_commit();
                    return Err(memory_admission_failure(
                        "scheduler-private/checkpoint",
                        source.to_string(),
                    ));
                }
            } else if let Err(source) = lease.finalize_pending() {
                // `reserve_private` has already mutated backend-owned
                // high-water state. A failed exact reconciliation is
                // quarantined by the lease and this scheduler must never
                // be reused as though that mutation did not happen.
                self.poison_scheduler_after_allocation_commit();
                return Err(memory_admission_failure(
                    "scheduler-private/commit",
                    source.to_string(),
                ));
            }
            private_lease = Some(lease);
        }

        // Exact CPU private reserve changes the backend generation. Refresh the
        // engine quote token after that mutation, but prove its new byte shape
        // still fits the already-admitted engine child before native commit.
        let mut engine_commit_requires_quarantine = false;
        let engine_commit = if let Some(transaction) = engine_transaction {
            let fresh_transaction = NativeMemoryAdmissionPlan::from_groups(quote_scheduler_groups(
                "scheduler-engine-refresh",
                &engine_batches,
            )?)
            .and_then(|fresh| transaction.rebind_fresh_plan(fresh));
            match fresh_transaction {
                Ok(transaction) => {
                    match transaction.commit_owner_attached_with(terminal_identity.clone(), || {
                        match plan.commit(terminal_identity.clone()) {
                            Ok(()) => {
                                engine_commit_requires_quarantine = true;
                                Ok(())
                            }
                            Err(error) => Err(error),
                        }
                    }) {
                        Ok(lease) => {
                            memory_owner.retain_scheduler_growth(lease);
                            Ok(())
                        }
                        Err(NativeOwnerAttachedMemoryError::NativeCommit {
                            source,
                            quarantined,
                        }) => {
                            let outcome = source.outcome();
                            debug_assert_eq!(
                                outcome.disposition() == BackendFailureDisposition::Quarantine,
                                quarantined,
                            );
                            Err(self.scheduler_plan_error(
                                "scheduler-plan/commit",
                                source.into_source(),
                                Some(outcome),
                                quarantined,
                            ))
                        }
                        Err(NativeOwnerAttachedMemoryError::PostAllocationStats { source }) => {
                            self.poison_scheduler_after_allocation_commit();
                            Err(memory_admission_error("scheduler-engine/reconcile", source))
                        }
                        Err(NativeOwnerAttachedMemoryError::BrokerCommit { source }) => {
                            self.poison_scheduler_after_allocation_commit();
                            Err(memory_admission_error(
                                "scheduler-engine/reconcile",
                                NativeMemoryAdmissionError::Planning(source),
                            ))
                        }
                        Err(NativeOwnerAttachedMemoryError::PrivateReserve {
                            source,
                            outcome,
                            ..
                        }) => {
                            let requires_quarantine =
                                outcome.disposition() == BackendFailureDisposition::Quarantine;
                            Err(self.scheduler_plan_error(
                                "scheduler-engine/validate",
                                source,
                                Some(outcome),
                                requires_quarantine,
                            ))
                        }
                        Err(error) => Err(memory_admission_failure(
                            "scheduler-engine/validate",
                            error.to_string(),
                        )),
                    }
                }
                Err(source) => Err(memory_admission_error("scheduler-engine/refresh", source)),
            }
        } else {
            match plan.commit(terminal_identity) {
                Ok(()) => {
                    engine_commit_requires_quarantine = true;
                    Ok(())
                }
                Err(error) => {
                    let outcome = error.outcome();
                    engine_commit_requires_quarantine = error.requires_quarantine();
                    Err(self.scheduler_plan_error(
                        "scheduler-plan/commit",
                        error.into_source(),
                        Some(outcome),
                        engine_commit_requires_quarantine,
                    ))
                }
            }
        };

        if let Err(error) = engine_commit {
            // A provisional provider has not computed yet, but its gate must not
            // remain pinned in a cached backend after scheduler commit fails.
            // After a recoverable pre-mutation failure, live private evidence
            // can close the gate. If native allocation may have changed or the
            // device is terminal, quarantine both ownership children: their
            // deltas can no longer be separated safely.
            if let Some(lease) = &private_lease
                && lease.is_pending()
            {
                if engine_commit_requires_quarantine {
                    // The enclosing scheduler may retain a partial arena and
                    // its engine child is already quarantined. Do not relabel
                    // that sibling growth as private or refund the private gate.
                    lease.quarantine();
                    self.poison_scheduler_after_allocation_commit();
                } else if lease.finalize_pending().is_err() {
                    self.poison_scheduler_after_allocation_commit();
                }
            }
            return Err(error);
        }
        if let Some(lease) = &private_lease
            && lease.is_pending()
            && let Err(source) = lease.rebase_after_sibling_allocation()
        {
            self.poison_scheduler_after_allocation_commit();
            return Err(memory_admission_failure(
                "scheduler-private/sibling-rebase",
                source.to_string(),
            ));
        }
        memory_owner
            .active_graph_address
            .set(Some(graph.as_ptr() as usize));
        if let Some(lifetime) = &mut self.scheduler_graph_lifetime {
            lifetime.graph = Some(graph);
        }
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.prepared();
        }
        Ok(())
    }

    fn scheduler_plan_error(
        &mut self,
        operation: &'static str,
        source: BackendMemoryAbiError,
        outcome: Option<BackendTerminalOutcome>,
        requires_poison: bool,
    ) -> GgmlCpuGraphError {
        if requires_poison {
            self.poison_scheduler_after_allocation_commit();
        }
        if let Some(outcome) = outcome {
            if outcome.release_proof == BackendReleaseProof::Proven
                && let Some(owner) = &self.scheduler_memory_owner
            {
                owner.release_scheduler_leases_after_native_recovery();
            }
            match outcome.status {
                BackendTerminalStatusClass::Cancelled => return GgmlCpuGraphError::Canceled,
                BackendTerminalStatusClass::DeviceLost => {
                    self.poison_scheduler_after_allocation_commit();
                    record_device_lost(operation, "typed terminal device-lost outcome");
                    return GgmlCpuGraphError::DeviceLost;
                }
                BackendTerminalStatusClass::BackendPoisoned => {
                    self.poison_scheduler_after_allocation_commit();
                    record_device_lost(operation, "typed terminal backend-poisoned outcome");
                    return GgmlCpuGraphError::BackendPoisoned;
                }
                BackendTerminalStatusClass::Capacity => {
                    record_capacity_failure(operation, "typed terminal capacity outcome");
                    return GgmlCpuGraphError::BackendSchedulerGraphAllocationFailed;
                }
                _ => {}
            }
        }
        match source {
            BackendMemoryAbiError::Status { status, .. }
                if status == ffi::GGML_STATUS_DEVICE_LOST
                    || status == ffi::GGML_STATUS_BACKEND_POISONED =>
            {
                self.poison_scheduler_after_allocation_commit();
                record_device_lost(operation, format!("ggml status {status}"));
                if status == ffi::GGML_STATUS_DEVICE_LOST {
                    GgmlCpuGraphError::DeviceLost
                } else {
                    GgmlCpuGraphError::BackendPoisoned
                }
            }
            BackendMemoryAbiError::Status { status, .. }
                if status == ffi::GGML_STATUS_ALLOC_FAILED =>
            {
                record_capacity_failure(operation, format!("ggml status {status}"));
                GgmlCpuGraphError::BackendSchedulerGraphAllocationFailed
            }
            source => memory_admission_failure(operation, source.to_string()),
        }
    }

    fn scheduler_terminal_identity(
        &self,
        resource_domains: Option<Vec<MemoryDomainKey>>,
    ) -> BackendTerminalIdentity {
        match resource_domains {
            Some(mut domains) => {
                domains.sort();
                domains.dedup();
                BackendTerminalIdentity::exact(
                    self.runner_identity.actual_provider,
                    self.runner_identity.actual_stable_device_id.clone(),
                    domains,
                )
            }
            None => BackendTerminalIdentity::unavailable(
                self.runner_identity.actual_provider,
                &self.runner_identity.actual_stable_device_id,
            ),
        }
    }

    fn poison_scheduler_after_allocation_commit(&mut self) {
        self.poisoned_after_failed_compute = true;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::MemoryCommitFailed);
        }
        if let Some(owner) = &self.scheduler_memory_owner {
            owner.poisoned.store(true, Ordering::Release);
        }
    }

    /// Preserve ggml's cancellation ordering: a request canceled before its
    /// first compute must not grow scheduler/backend high-water memory merely
    /// to discover the already-set flag inside the native compute call.
    pub(super) fn allocate_scheduler_graph_for_compute(
        &mut self,
        graph: NonNull<c_void>,
    ) -> Result<(), GgmlCpuGraphError> {
        if crate::ggml_runtime::thread_job_cancel_flag()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return self.finish_compute_result(Ok(ffi::GGML_STATUS_ABORTED));
        }
        self.allocate_scheduler_graph(graph)
    }

    fn prepare_direct_graph_private_gate(
        &mut self,
        graph: NonNull<c_void>,
    ) -> Result<(), GgmlCpuGraphError> {
        if self.scheduler.is_some()
            || !self.backend_kind.is_gpu_class()
            || self.direct_graph_private_prepared
        {
            return Ok(());
        }
        if let Some(lease) = self.backend_private_memory_owner.borrow().last().cloned() {
            // Cached GPU backends outlive each fresh-graph builder. GRAPH_PRIVATE
            // high-water is that backend's retained pool, so a second admit would
            // leave a live receipt owner until idle-unload even when retained
            // bytes stay zero.
            if lease.is_pending() {
                self.direct_graph_private_pending.push(lease);
            } else {
                lease.record_receipt_reuse();
            }
            self.direct_graph_private_prepared = true;
            return Ok(());
        }
        let Some(broker) =
            crate::models::native_execution_services::current_native_execution_memory_broker()
        else {
            #[cfg(test)]
            {
                self.direct_graph_private_prepared = true;
                return Ok(());
            }
            #[cfg(not(test))]
            {
                return Err(memory_admission_failure(
                    "direct-graph-private/broker",
                    "process-wide native execution memory broker is not installed",
                ));
            }
        };
        let request = ffi::GgmlBackendMemoryRequestV1 {
            kind: ffi::GGML_BACKEND_MEMORY_REQUEST_GRAPH_PRIVATE,
            request_id: 1,
            backend: self.backend.as_ptr(),
            graph: graph.as_ptr(),
            ..Default::default()
        };
        let semantics = NativeMemoryClaimSemantics {
            resource_id: "direct-graph-private-request-1".to_owned(),
            lifetime: AllocationLifetime::RunnerRetainedHighWater,
            phases: PhaseSet::ALL,
        };
        let abi = unsafe { BackendMemoryAbi::from_backend(self.backend.as_ptr()) }
            .map_err(|source| memory_admission_error("direct-graph-private/abi", source.into()))?;
        let group = NativeQuotedBackendGroup::quote(
            "direct-graph-private",
            backend_memory_identity(self.backend)?,
            abi,
            vec![request],
            BTreeMap::from([(1, semantics.clone())]),
            semantics,
        )
        .map_err(|source| memory_admission_error("direct-graph-private/quote", source))?;
        let transaction = NativeMemoryAdmissionPlan::from_groups(vec![group])
            .and_then(|plan| {
                plan.try_reserve(
                    &broker,
                    crate::models::native_execution_services::current_memory_reservation_cohort_id(
                    ),
                )
            })
            .map_err(|source| memory_admission_error("direct-graph-private/admit", source))?;
        let terminal_identity = self.scheduler_terminal_identity(Some(
            transaction
                .reservation_requests()
                .iter()
                .map(|request| request.domain.clone())
                .collect(),
        ));
        let provisional = transaction.requires_reconciliation();
        let lease = match transaction.reserve_backend_private_deferred(terminal_identity) {
            Ok(lease) => lease,
            Err(NativeBackendPrivateMemoryError::PrivateReserve {
                source, outcome, ..
            }) => {
                let requires_quarantine =
                    outcome.disposition() == BackendFailureDisposition::Quarantine;
                return Err(self.scheduler_plan_error(
                    "direct-graph-private/reserve",
                    source,
                    Some(outcome),
                    requires_quarantine,
                ));
            }
            Err(source) => {
                return Err(memory_admission_failure(
                    "direct-graph-private/reserve",
                    source.to_string(),
                ));
            }
        };
        self.backend_private_memory_owner
            .borrow_mut()
            .push(lease.clone());
        if provisional {
            self.direct_graph_private_pending.push(lease);
        } else if let Err(source) = lease.finalize_pending() {
            self.poison_scheduler_after_allocation_commit();
            return Err(memory_admission_failure(
                "direct-graph-private/commit",
                source.to_string(),
            ));
        }
        self.direct_graph_private_prepared = true;
        Ok(())
    }

    fn attest_live_runner_identity(&mut self) -> Result<(), GgmlCpuGraphError> {
        if self.identity_attested {
            let placement = crate::models::native_execution_services::current_execution_placement();
            if placement != self.runner_identity.placement {
                return Err(GgmlCpuGraphError::RunnerPlacementChanged {
                    expected: self.runner_identity.placement,
                    actual: placement,
                });
            }
            // Exact-route identity is a runner constant after the first
            // compute. Re-attesting it on Zipformer/HIP decode steps only
            // inflates RTF.
            let receipt_key =
                crate::models::native_execution_services::current_execution_receipt_collector()
                    .map(|receipt| receipt.identity_key());
            if self.observation_receipt_key != receipt_key {
                crate::models::native_execution_services::record_current_execution_backend_observation(
                    self.backend.as_ptr() as usize,
                    self.backend_kind,
                    &self.runner_identity.backend_name,
                    self.runner_identity.actual_provider,
                    &self.runner_identity.actual_stable_device_id,
                    self.runner_identity.actual_device.as_ref(),
                    self.scheduler.is_some(),
                );
                self.observation_receipt_key = receipt_key;
            }
            return Ok(());
        }
        attest_runner_execution_identity(
            self.backend,
            self.backend_kind,
            &self.runner_identity.backend_name,
            &self.runner_identity,
            self.scheduler.is_some(),
        )?;
        self.identity_attested = true;
        self.observation_receipt_key =
            crate::models::native_execution_services::current_execution_receipt_collector()
                .map(|receipt| receipt.identity_key());
        Ok(())
    }

    pub(super) fn compute_graph_with_memory_gate(
        &mut self,
        graph: NonNull<c_void>,
    ) -> Result<(), GgmlCpuGraphError> {
        if crate::ggml_runtime::thread_job_cancel_flag()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return self.finish_compute_result(Ok(ffi::GGML_STATUS_ABORTED));
        }
        self.attest_live_runner_identity()?;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.refresh_request_collector();
        }
        self.ensure_scheduler_graph_active(graph)?;
        self.prepare_direct_graph_private_gate(graph)?;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.ensure_prepared();
        }
        self.record_execution_placement(graph);
        #[cfg(test)]
        TEST_COMPUTE_GATE_ATTEMPT_COUNT.with(|count| count.set(count.get().saturating_add(1)));
        let kv_writes_reached_compute = self
            .lifecycle
            .as_mut()
            .is_some_and(|lifecycle| Self::registered_kv_writes_reached_by(graph, lifecycle));
        if self.lifecycle.is_some()
            && let Err(source) = self.observe_native_graph_lifecycle(
                graph,
                GgmlNativeGraphObservationPhase::BeforeCompute,
            )
        {
            return Err(self.fail_native_graph_lifecycle(source));
        }
        let compute_sequence = self
            .lifecycle
            .as_mut()
            .map(GgmlGraphLifecycleState::compute_started);
        let compute = compute_graph_with_current_job_cancel(self.backend, self.scheduler, graph);
        let result = self.finish_compute_result(compute);
        if result.is_ok()
            && self.lifecycle.is_some()
            && let Err(source) = self.observe_native_graph_lifecycle(
                graph,
                GgmlNativeGraphObservationPhase::AfterCompute,
            )
        {
            return Err(self.fail_native_graph_lifecycle(source));
        }
        if let (Some(lifecycle), Some(compute_sequence)) =
            (self.lifecycle.as_mut(), compute_sequence)
        {
            if result.is_ok() {
                lifecycle.compute_completed(compute_sequence, kv_writes_reached_compute);
            } else {
                lifecycle.poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::ComputeFailed);
            }
        }
        if result.is_ok()
            && !self.after_compute_memory_probed
            && crate::models::native_execution_services::current_execution_observation_sink()
                .is_some()
        {
            crate::ggml_runtime::backend_memory::record_backend_memory_probe(
                self.backend.as_ptr(),
                crate::ggml_runtime::backend_memory::BackendMemoryLifecyclePoint::AfterGraphCompute,
            );
            self.after_compute_memory_probed = true;
        }
        result
    }

    pub(super) fn ensure_backend_buffer(&mut self) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if let Some(graph) = self.prepared_graph {
            self.ensure_scheduler_graph_active(graph)?;
        }
        if self.frozen {
            if let Some(buffer) = self.buffer.as_ref() {
                buffer.record_receipt_reuse();
            }
            return Ok(());
        }
        self.frozen = true;
        if self.scheduler.is_some() && self.prepared_graph.is_some() {
            return Ok(());
        }
        if let Some(pool) = self.step_buffer_pool.as_deref_mut() {
            return bind_ctx_tensors_grow_to_fit(self.context, self.backend, pool);
        }
        let buffer = GgmlBackendBufferGuard::allocate(self.context, self.backend)?;
        self.buffer = Some(buffer);
        Ok(())
    }

    fn allocate_direct_graph(&mut self, graph: NonNull<c_void>) -> Result<(), GgmlCpuGraphError> {
        self.allocate_direct_graph_with(graph, GgmlGraphAllocatorGuard::allocate)
    }

    pub(super) fn allocate_direct_graph_with(
        &mut self,
        graph: NonNull<c_void>,
        allocate: impl FnOnce(
            NonNull<c_void>,
            NonNull<c_void>,
        ) -> Result<GgmlGraphAllocatorGuard, GgmlCpuGraphError>,
    ) -> Result<(), GgmlCpuGraphError> {
        self.ensure_not_poisoned()?;
        if self.frozen {
            if let Some(allocator) = self.graph_allocator.as_ref() {
                allocator.record_receipt_reuse();
            }
            return Ok(());
        }
        let allocator = allocate(graph, self.backend)?;
        self.graph_allocator = Some(allocator);
        self.frozen = true;
        Ok(())
    }

    #[allow(dead_code)]
    pub(super) fn validate_declared_output(
        &self,
        tensor: GgmlCpuTensor<'a>,
        expected_type: i32,
        expected_len: usize,
        seen: &mut HashSet<usize>,
    ) -> Result<(), GgmlCpuGraphError> {
        if tensor.owner_context != Some(self.context) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "output tensor does not belong to this graph builder context",
            });
        }
        let address = tensor.raw.as_ptr() as usize;
        if !self.declared_output_tensors.contains(&address) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "output tensor was not marked with set_output",
            });
        }
        if !seen.insert(address) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "duplicate output tensor declaration",
            });
        }
        self.ensure_tensor_type(tensor, expected_type, "declared graph output")?;
        self.ensure_tensor_contiguous(tensor, "declared graph output")?;
        let actual_len = self.tensor_nelements(tensor)?;
        if actual_len != expected_len {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "declared graph output element count mismatch",
            });
        }
        let element_width = if expected_type == ffi::GGML_TYPE_F32 {
            F32_WIDTH_BYTES
        } else {
            I32_WIDTH_BYTES
        };
        let expected_nbytes = expected_len.checked_mul(element_width).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "tensor byte width overflow",
            },
        )?;
        let actual_nbytes = self.tensor_nbytes(tensor);
        if actual_nbytes != expected_nbytes {
            return Err(GgmlCpuGraphError::OutputByteSizeMismatch {
                expected: expected_nbytes,
                actual: actual_nbytes,
            });
        }
        Ok(())
    }

    /// A readback error happens after a successful compute, so it must poison
    /// the graph just like a terminal compute result. In particular this does
    /// not re-enter the memory gate or touch already-finalized leases.
    pub(super) fn finish_readback_status(
        &mut self,
        status: c_int,
    ) -> Result<(), GgmlCpuGraphError> {
        if status == ffi::GGML_STATUS_SUCCESS {
            return Ok(());
        }
        self.poisoned_after_failed_compute = true;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::ReadbackFailed);
        }
        let mapped = map_compute_status(status);
        if matches!(
            mapped,
            Err(GgmlCpuGraphError::DeviceLost | GgmlCpuGraphError::BackendPoisoned)
        ) {
            mark_backend_poisoned_sticky(self.backend);
            if let Some(owner) = &self.scheduler_memory_owner {
                owner.poisoned.store(true, Ordering::Release);
            }
        }
        mapped
    }

    pub(super) fn finish_output_read(
        &mut self,
        status: c_int,
        bytes: usize,
    ) -> Result<Option<crate::ggml_runtime::GgmlComputeEvidenceRef>, GgmlCpuGraphError> {
        self.finish_readback_status(status)?;
        Ok(self
            .lifecycle
            .as_ref()
            .and_then(|lifecycle| lifecycle.output_read(bytes)))
    }

    pub(super) fn fail_output_evidence(&mut self, reason: &'static str) -> GgmlCpuGraphError {
        // A successful native compute may already have committed KV writes.
        // Never allow an evidence-integrity failure to trigger a retry on the
        // same graph/session.
        self.poisoned_after_failed_compute = true;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::Explicit);
        }
        GgmlCpuGraphError::GraphLifecycleEvidenceFailed {
            reason: reason.to_string(),
        }
    }

    pub(super) fn ensure_not_poisoned(&self) -> Result<(), GgmlCpuGraphError> {
        if self
            .scheduler_memory_owner
            .as_ref()
            .is_some_and(|owner| owner.poisoned.load(Ordering::Acquire))
        {
            Err(GgmlCpuGraphError::BackendSchedulerPoisoned)
        } else if self.poisoned_after_failed_compute {
            Err(GgmlCpuGraphError::GraphSessionPoisoned)
        } else {
            Ok(())
        }
    }

    /// Maps the raw compute outcome to a typed result and updates poison
    /// state. Every non-success outcome poisons *this* session/graph (the
    /// existing `poisoned_after_failed_compute` contract -- never reuse a
    /// handle that may have partially executed). `DeviceLost` and
    /// `BackendPoisoned` additionally poison the backend itself, stickily,
    /// across every future session on this thread (see
    /// `mark_backend_poisoned_sticky`): those two statuses mean the backend
    /// handle is not just mid-failure but permanently unusable, which is a
    /// strictly larger blast radius than a bad graph/session.
    pub(super) fn finish_compute_result(
        &mut self,
        result: Result<c_int, GgmlCpuGraphError>,
    ) -> Result<(), GgmlCpuGraphError> {
        // Vulkan/CUDA graph-private pools can first grow while encoding the
        // first compute. Their provisional physical-domain gate deliberately
        // survives scheduler allocation and is reconciled only now. On a
        // failed compute the same call either accounts the observed high water
        // or quarantines it; the gate is never silently refunded.
        let mut private_finalize_error = self
            .scheduler_memory_owner
            .as_ref()
            .and_then(|owner| owner.finalize_pending_backend_private_leases().err());
        for lease in std::mem::take(&mut self.direct_graph_private_pending) {
            if let Err(source) = lease.finalize_pending()
                && private_finalize_error.is_none()
            {
                private_finalize_error = Some(source);
            }
        }
        match result {
            Ok(status) if status == ffi::GGML_STATUS_SUCCESS => {
                if let Some(source) = private_finalize_error {
                    self.poison_scheduler_after_allocation_commit();
                    Err(memory_admission_failure(
                        "scheduler-private/first-compute-reconcile",
                        source.to_string(),
                    ))
                } else {
                    Ok(())
                }
            }
            Ok(status) => {
                self.poisoned_after_failed_compute = true;
                if let Some(lifecycle) = self.lifecycle.as_mut() {
                    lifecycle.poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::ComputeFailed);
                }
                if private_finalize_error.is_some()
                    && let Some(owner) = &self.scheduler_memory_owner
                {
                    owner.poisoned.store(true, Ordering::Release);
                }
                let mapped = map_compute_status(status);
                if matches!(
                    mapped,
                    Err(GgmlCpuGraphError::DeviceLost | GgmlCpuGraphError::BackendPoisoned)
                ) {
                    mark_backend_poisoned_sticky(self.backend);
                    if let Some(owner) = &self.scheduler_memory_owner {
                        owner.poisoned.store(true, Ordering::Release);
                    }
                }
                mapped
            }
            Err(error) => {
                self.poisoned_after_failed_compute = true;
                if let Some(lifecycle) = self.lifecycle.as_mut() {
                    lifecycle.poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::ComputeFailed);
                }
                if private_finalize_error.is_some()
                    && let Some(owner) = &self.scheduler_memory_owner
                {
                    owner.poisoned.store(true, Ordering::Release);
                }
                Err(error)
            }
        }
    }

    /// KV roots are registered at construction. At a request boundary rebuild
    /// an uninstrumented graph once if the next caller needs a compute witness;
    /// never infer KV writes after the fact or mint graph IDs on ordinary calls.
    pub(crate) fn needs_lifecycle_instrumentation(&self) -> bool {
        self.lifecycle.is_none()
            && crate::ggml_runtime::current_graph_lifecycle_collector().is_some()
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poisoned_after_failed_compute
            || self
                .scheduler_memory_owner
                .as_ref()
                .is_some_and(|owner| owner.poisoned.load(Ordering::Acquire))
    }

    pub(crate) fn mark_poisoned_after_failed_compute(&mut self) {
        self.poisoned_after_failed_compute = true;
        if let Some(lifecycle) = self.lifecycle.as_mut() {
            lifecycle.poisoned(crate::ggml_runtime::GgmlGraphPoisonReason::Explicit);
        }
    }

    pub(super) fn build_forward_graph(
        &self,
        outputs: &[GgmlCpuTensor<'a>],
    ) -> Result<NonNull<c_void>, GgmlCpuGraphError> {
        self.build_forward_graph_iter(outputs.iter().copied())
    }

    pub(super) fn build_forward_graph_iter(
        &self,
        outputs: impl IntoIterator<Item = GgmlCpuTensor<'a>>,
    ) -> Result<NonNull<c_void>, GgmlCpuGraphError> {
        let graph = self.allocate_forward_graph("ggml_new_graph_custom")?;
        for root in &self.side_effect_roots {
            unsafe { ffi::ggml_build_forward_expand(graph.as_ptr(), root.as_ptr()) };
        }
        for output in outputs {
            // Compatibility readback paths can supply roots without a prior
            // set_output call. They need the same storage lifetime guarantee.
            self.preserve_output_storage(output);
            unsafe { ffi::ggml_build_forward_expand(graph.as_ptr(), output.raw.as_ptr()) };
        }
        Ok(graph)
    }

    fn allocate_forward_graph(
        &self,
        step: &'static str,
    ) -> Result<NonNull<c_void>, GgmlCpuGraphError> {
        let graph = NonNull::new(unsafe {
            ffi::ggml_new_graph_custom(self.context.as_ptr(), self.graph_size, false)
        })
        .ok_or(GgmlCpuGraphError::GraphBuildFailed { step })?;
        if self.native_capture_allowed {
            unsafe { ggml_graph_set_capture_allowed(graph.as_ptr(), true) };
        }
        Ok(graph)
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only seam: force the copied-weight fallback even when the backend
    /// can host-import the mapping. Used to prove host-import and copied
    /// bindings are distinct physical owners under the same publication API.
    pub(super) static TEST_FORCE_COPIED_WEIGHT_BINDING: Cell<bool> = const { Cell::new(false) };
    /// Test-only seam: when set, the next `compute_graph_with_current_job_cancel`
    /// call returns this status instead of calling the real ggml FFI, so tests
    /// can inject a terminal completion status (e.g. `DeviceLost`) without a
    /// real faulty device. Cleared after one use.
    static TEST_GRAPH_COMPUTE_STATUS_OVERRIDE: RefCell<Option<c_int>> = const { RefCell::new(None) };
    /// Test-only seam: counts every tensor readback (`ggml_backend_tensor_get`)
    /// issued through [`read_tensor_bytes`], so tests can assert that a
    /// terminal graph-compute failure produced zero readbacks.
    pub(super) static TEST_TENSOR_READBACK_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Test-only seam: counts calls that passed the Rust-side gate and entered
    /// `compute_graph_with_current_job_cancel`. This is an attempt count, not
    /// proof that native FFI submission occurred; use the native-submission
    /// counter below for that assertion.
    static TEST_COMPUTE_GATE_ATTEMPT_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Test-only seam: counts actual invocations of one of ggml's native graph
    /// submission entry points. Test status overrides deliberately do not
    /// increment it because they bypass native FFI.
    static TEST_NATIVE_GRAPH_SUBMISSION_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Test-only seam: substitutes the next tensor-get completion status after
    /// a graph has computed successfully. Cleared after one use.
    static TEST_TENSOR_READBACK_STATUS_OVERRIDE: RefCell<Option<c_int>> = const { RefCell::new(None) };
    pub(super) static TEST_TENSOR_READBACK_STATUS_DELAY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) struct ForceCopiedWeightBindingGuard;

#[cfg(test)]
impl Drop for ForceCopiedWeightBindingGuard {
    fn drop(&mut self) {
        TEST_FORCE_COPIED_WEIGHT_BINDING.with(|flag| flag.set(false));
    }
}

#[cfg(test)]
pub(super) fn force_copied_weight_binding() -> ForceCopiedWeightBindingGuard {
    TEST_FORCE_COPIED_WEIGHT_BINDING.with(|flag| flag.set(true));
    ForceCopiedWeightBindingGuard
}

#[cfg(test)]
fn take_test_graph_compute_status_override() -> Option<c_int> {
    TEST_GRAPH_COMPUTE_STATUS_OVERRIDE.with(|cell| cell.borrow_mut().take())
}

#[cfg(test)]
pub(crate) fn install_test_graph_compute_status_override(status: c_int) {
    TEST_GRAPH_COMPUTE_STATUS_OVERRIDE.with(|cell| *cell.borrow_mut() = Some(status));
}

#[cfg(test)]
pub(crate) fn test_tensor_readback_count() -> usize {
    TEST_TENSOR_READBACK_COUNT.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn reset_test_tensor_readback_count() {
    TEST_TENSOR_READBACK_COUNT.with(|count| count.set(0));
}

#[cfg(test)]
pub(super) fn take_test_tensor_readback_status_override() -> Option<c_int> {
    if TEST_TENSOR_READBACK_STATUS_DELAY.with(|delay| {
        let remaining = delay.get();
        delay.set(remaining.saturating_sub(1));
        remaining > 0
    }) {
        return None;
    }
    TEST_TENSOR_READBACK_STATUS_OVERRIDE.with(|cell| cell.borrow_mut().take())
}

#[cfg(test)]
pub(crate) fn install_test_tensor_readback_status_override(status: c_int) {
    TEST_TENSOR_READBACK_STATUS_DELAY.with(|delay| delay.set(0));
    TEST_TENSOR_READBACK_STATUS_OVERRIDE.with(|cell| *cell.borrow_mut() = Some(status));
}

#[cfg(test)]
pub(crate) fn test_compute_gate_attempt_count() -> usize {
    TEST_COMPUTE_GATE_ATTEMPT_COUNT.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn reset_test_compute_gate_attempt_count() {
    TEST_COMPUTE_GATE_ATTEMPT_COUNT.with(|count| count.set(0));
}

#[cfg(test)]
pub(crate) fn test_native_graph_submission_count() -> usize {
    TEST_NATIVE_GRAPH_SUBMISSION_COUNT.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn reset_test_native_graph_submission_count() {
    TEST_NATIVE_GRAPH_SUBMISSION_COUNT.with(|count| count.set(0));
}

#[cfg(test)]
fn record_test_native_graph_submission() {
    TEST_NATIVE_GRAPH_SUBMISSION_COUNT.with(|count| count.set(count.get().saturating_add(1)));
}

pub(super) fn validate_graph_cancel_capability(
    status: c_int,
    capability: ffi::GgmlBackendGraphCancelCapability,
) -> Result<(), GgmlCpuGraphError> {
    let valid_pair = matches!(
        (capability.mechanism, capability.observation_granularity),
        (
            ffi::GGML_BACKEND_GRAPH_CANCEL_DISABLED,
            ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_NONE
        ) | (
            ffi::GGML_BACKEND_GRAPH_CANCEL_SEGMENTED,
            ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
                | ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_GRAPH_COMPLETION
        ) | (
            ffi::GGML_BACKEND_GRAPH_CANCEL_NATIVE,
            ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_SUBMISSION_CHECKPOINT
                | ffi::GGML_BACKEND_GRAPH_CANCEL_OBSERVATION_GRAPH_COMPLETION
        )
    );
    let disabled_after_success = status == ffi::GGML_STATUS_SUCCESS
        && capability.mechanism == ffi::GGML_BACKEND_GRAPH_CANCEL_DISABLED;
    if valid_pair && !disabled_after_success {
        return Ok(());
    }
    Err(GgmlCpuGraphError::GraphCancellationContractFailed {
        mechanism: capability.mechanism,
        observation_granularity: capability.observation_granularity,
    })
}

/// Compute one graph under the current job's cancel flag. The cloned Arc owns
/// the callback data for exactly this synchronous FFI call; neither the shared
/// backend layer nor a cached backend retains the raw pointer after return.
fn compute_graph_with_current_job_cancel(
    backend: NonNull<c_void>,
    scheduler: Option<NonNull<c_void>>,
    graph: NonNull<c_void>,
) -> Result<c_int, GgmlCpuGraphError> {
    #[cfg(test)]
    if let Some(status) = take_test_graph_compute_status_override() {
        // Simulates the new ggml contract where `ggml_backend_*graph_compute`
        // already reports the merged submit+completion status: the "submit"
        // itself (this call) returns Ok, carrying a terminal status value
        // instead of a separate later completion signal.
        return Ok(status);
    }
    let Some(flag) = crate::ggml_runtime::thread_job_cancel_flag() else {
        return Ok(unsafe {
            scheduler.map_or_else(
                || {
                    #[cfg(test)]
                    record_test_native_graph_submission();
                    ffi::ggml_backend_graph_compute(backend.as_ptr(), graph.as_ptr())
                },
                |scheduler| {
                    #[cfg(test)]
                    record_test_native_graph_submission();
                    ffi::ggml_backend_sched_graph_compute(scheduler.as_ptr(), graph.as_ptr())
                },
            )
        });
    };

    let mut capability = ffi::GgmlBackendGraphCancelCapability::default();
    let callback = Some(openasr_ggml_abort_trampoline as unsafe extern "C" fn(*mut c_void) -> bool);
    let data = Arc::as_ptr(&flag) as *mut c_void;
    let status = unsafe {
        if let Some(scheduler) = scheduler {
            #[cfg(test)]
            record_test_native_graph_submission();
            ffi::ggml_backend_sched_graph_compute_with_abort(
                scheduler.as_ptr(),
                graph.as_ptr(),
                callback,
                data,
                &mut capability,
            )
        } else {
            #[cfg(test)]
            record_test_native_graph_submission();
            ffi::ggml_backend_graph_compute_with_abort(
                backend.as_ptr(),
                graph.as_ptr(),
                callback,
                data,
                &mut capability,
            )
        }
    };
    validate_graph_cancel_capability(status, capability)?;
    Ok(status)
}

/// Map a ggml graph-compute or tensor-transfer status code into a typed
/// graph error.
///
/// Centralized so every call site agrees on the vendored ggml enum: SUCCESS
/// stays Ok, ABORTED becomes the cancel-shaped [`GgmlCpuGraphError::Aborted`]
/// (never a bare `ComputeFailed`), the validation/type/shape errors this
/// module raises directly never route through here, and each other known
/// `ggml_status` value gets its own typed variant so callers can tell
/// validation-shaped failures apart from device/backend-shaped ones. An
/// unrecognized status fails closed as [`GgmlCpuGraphError::UnknownComputeStatus`]
/// rather than being silently treated as a known terminal state.
pub(super) fn map_compute_status(status: c_int) -> Result<(), GgmlCpuGraphError> {
    match status {
        ffi::GGML_STATUS_SUCCESS => Ok(()),
        ffi::GGML_STATUS_ABORTED => Err(GgmlCpuGraphError::Aborted),
        ffi::GGML_STATUS_ALLOC_FAILED => {
            record_capacity_failure("ggml-status", "GGML_STATUS_ALLOC_FAILED");
            Err(GgmlCpuGraphError::AllocationFailed)
        }
        ffi::GGML_STATUS_FAILED => Err(GgmlCpuGraphError::ComputeFailed { status }),
        ffi::GGML_STATUS_EXECUTION_FAILED => Err(GgmlCpuGraphError::ExecutionFailed),
        ffi::GGML_STATUS_DEVICE_LOST => {
            record_device_lost("ggml-status", "GGML_STATUS_DEVICE_LOST");
            Err(GgmlCpuGraphError::DeviceLost)
        }
        ffi::GGML_STATUS_BACKEND_POISONED => {
            record_device_lost("ggml-status", "GGML_STATUS_BACKEND_POISONED");
            Err(GgmlCpuGraphError::BackendPoisoned)
        }
        status => Err(GgmlCpuGraphError::UnknownComputeStatus { status }),
    }
}

/// ggml abort_callback trampoline. `data` is `Arc::as_ptr` of the job's cancel
/// [`AtomicBool`] (never null for a compute-scoped cancellation call).
/// Wait-free load; pause is intentionally ignored (pause stays L0 slice-boundary
/// only). Body is panic-free (null-check + `AtomicBool::load`); no `catch_unwind`
/// on the per-node CPU hot path.
pub(super) unsafe extern "C" fn openasr_ggml_abort_trampoline(data: *mut c_void) -> bool {
    crate::ggml_runtime::cancel_flag_requested_from_data(data)
}
