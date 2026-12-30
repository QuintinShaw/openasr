use super::*;

pub(super) fn execution_intent_from_backend_env(raw: Option<&str>) -> Option<ExecutionIntent> {
    let value = raw.map(str::trim).filter(|value| !value.is_empty())?;
    if value.eq_ignore_ascii_case("cpu") {
        return Some(ExecutionIntent::CpuOnly);
    }
    if value.eq_ignore_ascii_case("gpu") {
        return Some(ExecutionIntent::AcceleratedOnly);
    }
    let provider = if value.eq_ignore_ascii_case("metal") {
        ExecutionProvider::Metal
    } else if value.eq_ignore_ascii_case("cuda") {
        ExecutionProvider::Cuda
    } else if value.eq_ignore_ascii_case("hip") || value.eq_ignore_ascii_case("rocm") {
        ExecutionProvider::Hip
    } else if value.eq_ignore_ascii_case("vulkan") {
        ExecutionProvider::Vulkan
    } else {
        return None;
    };
    Some(ExecutionIntent::ConstrainedAcceleratedOnly(
        AcceleratedDeviceConstraint::Provider(provider),
    ))
}

/// Resolve the process-wide developer/backend override into the same typed
/// request intent consumed by the unified execution policy. The environment
/// is read exactly once at the native boundary; every main and auxiliary
/// stage then receives a clone of this immutable value.
pub(super) fn request_execution_intent(target: Option<crate::ExecutionTarget>) -> ExecutionIntent {
    let backend_env = std::env::var(GgmlCpuGraphConfig::BACKEND_ENV).ok();
    request_execution_intent_with_backend_env(target, backend_env.as_deref())
}

pub(super) fn request_execution_intent_with_backend_env(
    target: Option<crate::ExecutionTarget>,
    backend_env: Option<&str>,
) -> ExecutionIntent {
    match target.unwrap_or_default() {
        crate::ExecutionTarget::Cpu => ExecutionIntent::CpuOnly,
        crate::ExecutionTarget::Accelerated => {
            match execution_intent_from_backend_env(backend_env) {
                Some(intent @ ExecutionIntent::ConstrainedAcceleratedOnly(_)) => intent,
                _ => ExecutionIntent::AcceleratedOnly,
            }
        }
        crate::ExecutionTarget::Auto => {
            execution_intent_from_backend_env(backend_env).unwrap_or(ExecutionIntent::Auto)
        }
        device @ crate::ExecutionTarget::Device(_) => ExecutionIntent::from(device),
    }
}
// Stage-weighted progress for the in-flight native file transcription.
// Registry + plan + overall math live in `transcription_progress`; this
// module only owns decode-slice sub-progress and wires real pipeline events
// into the shared reporter. Without a real event the overall fraction never
// increases (no fixed fake percentages, no time-based auto-climb).

pub(super) fn resolve_native_execution_plan(
    execution_services: &NativeExecutionServices,
    selected_family: &GgmlFamilyAdapterDescriptor,
    intent: ExecutionIntent,
) -> Result<ExecutionPlan, BackendError> {
    let inventory = enumerate_compute_devices_from_ggml(&crate::ggml_available_devices());
    execution_services
        .policy_resolver()
        .resolve(
            intent,
            crate::arch::family_auto_gpu_policy_for_model_architecture(
                selected_family.model_architecture,
            ),
            selected_family.execution_capabilities,
            &inventory,
        )
        .map_err(execution_policy_error_to_backend)
}

pub(super) fn resolve_auxiliary_execution_plan(
    execution_services: &NativeExecutionServices,
    architecture_id: &'static str,
    request_intent: &ExecutionIntent,
) -> Result<ExecutionPlan, BackendError> {
    crate::models::policy_resolved_aux_runtime::resolve_auxiliary_execution_plan(
        execution_services,
        architecture_id,
        request_intent,
    )
    .map_err(|error| match error {
        crate::models::policy_resolved_aux_runtime::AuxiliaryExecutionPlanError::Policy(policy) => {
            execution_policy_error_to_backend(policy)
        }
        other => BackendError::NativeFailClosed {
            reason: other.to_string(),
        },
    })
}

pub(super) fn resolve_longform_vad_execution_plan(
    execution_services: &NativeExecutionServices,
    request_intent: &ExecutionIntent,
) -> Result<ExecutionPlan, BackendError> {
    let inventory = enumerate_compute_devices_from_ggml(&crate::ggml_available_devices());
    execution_services
        .policy_resolver()
        .resolve(
            request_intent.clone(),
            crate::diarize::vad::STREAM_VAD_OFFLINE_AUTO_GPU_POLICY,
            crate::diarize::vad::stream_vad_execution_capabilities(),
            &inventory,
        )
        .map_err(execution_policy_error_to_backend)
}

/// Execute one independent auxiliary model stage transactionally. A stage may
/// deliberately treat non-resource errors as a no-op (punctuation does); a
/// typed allocator/device failure still invalidates that candidate even when
/// the inner stage swallowed its ordinary error, so Auto can try its next
/// semantics-equivalent placement instead of silently dropping the stage.
pub(super) fn run_auxiliary_stage_with_policy<T>(
    execution_services: &NativeExecutionServices,
    execution_plan: &ExecutionPlan,
    stage: &'static str,
    activation_quote: crate::models::native_execution_services::CandidateActivationQuoteSource,
    mut operation: impl FnMut(&ExecutionCandidate) -> Result<T, BackendError>,
) -> Result<T, PolicyResolvedAuxRuntimeError<BackendError>> {
    let candidates = execution_plan.candidates();
    for (candidate_index, candidate) in candidates.iter().enumerate() {
        let _quote = crate::models::native_execution_services::install_candidate_activation_quote(
            activation_quote.clone(),
        );
        let attempt = crate::models::native_execution_services::run_execution_candidate_attempt(
            execution_services,
            candidate,
            || {
                if crate::ggml_runtime::thread_job_cancel_requested() {
                    return Err(BackendError::TranscriptionCanceled);
                }
                operation(candidate)
            },
        );
        if crate::ggml_runtime::thread_job_cancel_requested() {
            return Err(PolicyResolvedAuxRuntimeError::Operation(
                BackendError::TranscriptionCanceled,
            ));
        }
        match (attempt.result, attempt.candidate_failure) {
            (Ok(value), None) => {
                crate::models::policy_resolved_aux_runtime::log_auxiliary_candidate_selected(
                    stage, candidate,
                );
                return Ok(value);
            }
            (Err(error), None) => {
                return Err(PolicyResolvedAuxRuntimeError::Operation(error));
            }
            (result, Some(failure)) => {
                if candidate_index + 1 == candidates.len() {
                    return Err(PolicyResolvedAuxRuntimeError::CandidatesExhausted {
                        stage,
                        failure,
                        source: crate::models::native_execution_services::execution_candidate_failure_source(result),
                    });
                }
                crate::stage_timing::log_detail_event(
                    "native_transcribe",
                    format_args!(
                        "stage=auxiliary_execution_candidate event=retry auxiliary_stage={stage} provider={} placement={:?} failure={:?} operation={}",
                        candidate.device.route.provider,
                        candidate.placement,
                        failure.kind,
                        failure.operation,
                    ),
                );
                let _ =
                    crate::models::native_execution_services::execution_candidate_failure_source(
                        result,
                    );
            }
        }
    }
    Err(PolicyResolvedAuxRuntimeError::EmptyPlan { stage })
}

pub(super) fn required_auxiliary_stage_error(
    error: PolicyResolvedAuxRuntimeError<BackendError>,
) -> BackendError {
    match error {
        PolicyResolvedAuxRuntimeError::Operation(error) => error,
        error => BackendError::NativeFailClosed {
            reason: error.to_string(),
        },
    }
}

fn execution_policy_error_to_backend(error: ExecutionPolicyError) -> BackendError {
    match error {
        ExecutionPolicyError::Route(error) => BackendError::from_execution_route_error(error),
        other => BackendError::NativeFailClosed {
            reason: format!("could not resolve an execution candidate: {other}"),
        },
    }
}

pub(super) fn resolved_runtime_for_candidate(
    candidate: &ExecutionCandidate,
    auto_gpu_policy: crate::ggml_runtime::AutoGpuPolicy,
) -> crate::ggml_runtime::ResolvedFamilyRuntimeInput {
    crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
        crate::models::device_greedy_token::request_backend_preference_for_candidate(candidate),
        auto_gpu_policy,
    )
}
