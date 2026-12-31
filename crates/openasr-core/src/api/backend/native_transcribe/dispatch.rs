use super::*;

/// Run one `run_dispatch_once` with per-decode-work progress wired to the
/// decode stage window for `slice_samples`, then `complete_slice` on success.
#[allow(clippy::too_many_arguments)]
fn run_dispatch_once_with_progress(
    dispatch: &GgmlAsrExecutionDispatch,
    execution_services: &Arc<NativeExecutionServices>,
    verified_pack: &VerifiedPack,
    selected_family: &GgmlFamilyAdapterDescriptor,
    candidate: &ExecutionCandidate,
    chunk: PcmSlice,
    request_options: GgmlAsrExecutionOptions,
    backend_preference: GgmlAsrBackendPreference,
    resolved_preference: Option<RequestBackendPreference>,
    auto_gpu_policy: crate::ggml_runtime::AutoGpuPolicy,
    execution_context: &Arc<crate::RequestExecutionContext>,
    decode_progress: &DecodeProgress,
    slice_samples: u64,
) -> Result<GgmlAsrExecutionResult, BackendError> {
    let window = decode_progress.slice_progress_window(slice_samples);
    let reporter = decode_progress.reporter.clone();
    let observer =
        crate::api::backend::WorkProgressObserver::new(move |completed_work, total_work| {
            if should_publish_decode_work(completed_work, total_work) {
                reporter.report_fraction(decode_work_fraction(window, completed_work, total_work));
            }
        });
    let execution_context =
        Arc::new(execution_context.with_decode_work_progress_observer(observer));
    let result = run_dispatch_once(
        dispatch,
        execution_services,
        verified_pack,
        selected_family,
        candidate,
        chunk,
        request_options,
        backend_preference,
        resolved_preference,
        auto_gpu_policy,
        &execution_context,
    )?;
    decode_progress.complete_slice(slice_samples);
    Ok(result)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SliceExecutionFallback {
    pub(super) failures: Vec<(ExecutionCandidate, ExecutionCandidateFailure)>,
    pub(super) selected: ExecutionCandidate,
}

pub(super) fn candidate_execution_lane(
    candidate: &ExecutionCandidate,
) -> Option<crate::models::native_execution_services::ExecutionLaneKey> {
    let backend = match candidate.device.route.provider {
        crate::device::execution_route::ExecutionProvider::Cpu => GgmlCpuGraphBackend::Cpu,
        crate::device::execution_route::ExecutionProvider::Metal => GgmlCpuGraphBackend::Metal,
        crate::device::execution_route::ExecutionProvider::Cuda
        | crate::device::execution_route::ExecutionProvider::Hip
        | crate::device::execution_route::ExecutionProvider::Vulkan => GgmlCpuGraphBackend::Gpu,
        crate::device::execution_route::ExecutionProvider::Accelerator
        | crate::device::execution_route::ExecutionProvider::Unknown => return None,
    };
    crate::models::native_execution_services::ExecutionLaneKey::from_candidate(candidate, backend)
        .ok()
}

fn log_candidate_failure_context(error: &BackendError, candidate: &ExecutionCandidate) {
    let lane = candidate_execution_lane(candidate);
    log_failure_context(classify_backend_error_for_failure_log(error), lane.as_ref());
}

/// Runs one slice through the immutable execution plan. Every attempt covers
/// decoder-state planning plus the complete family dispatch. A later candidate
/// is tried only when the failing attempt's allocator/device boundary recorded
/// a typed candidate-local failure; ordinary decode/input/model errors fail
/// closed without inspecting their text. `AcceleratedOnly` and `Exact` plans
/// contain no CPU candidate, so this loop cannot weaken those user intents.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_dispatch_once_with_progress_and_policy(
    dispatch: &GgmlAsrExecutionDispatch,
    execution_services: &Arc<NativeExecutionServices>,
    verified_pack: &VerifiedPack,
    selected_family: &GgmlFamilyAdapterDescriptor,
    chunk: PcmSlice,
    request_options: GgmlAsrExecutionOptions,
    execution_plan: &ExecutionPlan,
    auto_gpu_policy: crate::ggml_runtime::AutoGpuPolicy,
    execution_context: &Arc<crate::RequestExecutionContext>,
    decode_progress: &DecodeProgress,
    slice_samples: u64,
    slice_label: &str,
) -> Result<(GgmlAsrExecutionResult, Option<SliceExecutionFallback>), BackendError> {
    let mut failures = Vec::new();
    let candidates = execution_plan.candidates();
    let _receipt_guard =
        crate::models::native_execution_services::install_execution_receipt_collector(
            execution_context.native_execution_receipt(),
        );
    for (candidate_index, candidate) in candidates.iter().enumerate() {
        let backend_preference = super::super::coarse_backend_preference_for_candidate(candidate);
        let _activation_pack =
            crate::models::native_execution_services::install_candidate_activation_pack(
                verified_pack.clone(),
            );
        let attempt = crate::models::native_execution_services::run_execution_candidate_attempt(
            execution_services.as_ref(),
            candidate,
            || {
                if execution_context.is_canceled() {
                    return Err(BackendError::TranscriptionCanceled);
                }
                run_dispatch_once_with_progress(
                    dispatch,
                    execution_services,
                    verified_pack,
                    selected_family,
                    candidate,
                    chunk.clone(),
                    request_options.clone(),
                    backend_preference,
                    crate::models::device_greedy_token::request_backend_preference_for_candidate(
                        candidate,
                    ),
                    auto_gpu_policy,
                    execution_context,
                    decode_progress,
                    slice_samples,
                )
            },
        );
        if execution_context.is_canceled() {
            return Err(BackendError::TranscriptionCanceled);
        }
        match (attempt.result, attempt.candidate_failure) {
            (Ok(result), None) => {
                let fallback = (!failures.is_empty()).then(|| SliceExecutionFallback {
                    failures,
                    selected: candidate.clone(),
                });
                return Ok((result, fallback));
            }
            (Err(error), None) => {
                log_candidate_failure_context(&error, candidate);
                return Err(error);
            }
            (result, Some(failure)) => {
                let error = crate::models::native_execution_services::execution_candidate_failure_source(result)
                    .unwrap_or_else(|| BackendError::NativeFailClosed {
                        reason: format!(
                            "execution candidate reported {:?} during '{}' despite returning success: {}",
                            failure.kind, failure.operation, failure.detail
                        ),
                    });
                if candidate_index + 1 == candidates.len() {
                    log_candidate_failure_context(&error, candidate);
                    return Err(error);
                }
                crate::stage_timing::log_detail_event(
                    "native_transcribe",
                    format_args!(
                        "stage=execution_candidate event=retry slice={slice_label} provider={} placement={:?} failure={:?} operation={}",
                        candidate.device.route.provider,
                        candidate.placement,
                        failure.kind,
                        failure.operation,
                    ),
                );
                failures.push((candidate.clone(), failure));
            }
        }
    }
    Err(BackendError::NativeFailClosed {
        reason: "execution policy produced no candidate attempts".to_string(),
    })
}

fn dispatch_error_to_backend(
    error: GgmlAsrExecutionError,
    execution_context: &crate::RequestExecutionContext,
) -> BackendError {
    // L1 cooperative cancel (token-loop) and L0 slice cancel both leave the
    // active control flagged. Prefer the typed cancel surface over a generic
    // fail-closed reason so CLI/native and server agree on
    // `BackendError::TranscriptionCanceled` (HTTP 409). Also recognize the
    // stable cancel marker embedded in family executor reason strings as a
    // belt-and-suspenders signal for a decode path that stringified a
    // `Canceled` variant before it reached here.
    if execution_context.is_canceled() || is_cooperative_cancel_reason(&error.to_string()) {
        return BackendError::TranscriptionCanceled;
    }
    match error {
        GgmlAsrExecutionError::ExecutorUnavailable { .. } => BackendError::NativeFailClosed {
            reason: format!(
                "{error}. Native ggml dispatch does not fall back to non-GGUF runtime paths."
            ),
        },
        GgmlAsrExecutionError::ExecutionRoute(error) => {
            BackendError::from_execution_route_error(error)
        }
        other => {
            // Family executors historically stringify `GgmlCpuGraphError` into
            // `ExecutorFailed.reason`. Recover the typed route failure when the
            // Display text still embeds it so Exact/init failures stay
            // `ExecutionDevice*` end-to-end.
            if let Some(route_error) =
                crate::device::execution_route::ExecutionRouteError::from_embedded_message(
                    &other.to_string(),
                )
            {
                return BackendError::from_execution_route_error(route_error);
            }
            BackendError::NativeFailClosed {
                reason: other.to_string(),
            }
        }
    }
}

/// Stable substrings shared by cooperative-cancel error paths.
///
/// Matches:
/// - `Seq2SeqGreedyDecodeError::Canceled` / family greedy bridges
///   (`"... canceled by transcription control"`)
/// - `GgmlCpuGraphError::Aborted` (`"aborted by cancel request"`)
///
/// Used as a belt-and-suspenders signal when the active control handle is no
/// longer bound on this thread.
pub(super) fn is_cooperative_cancel_reason(reason: &str) -> bool {
    reason.contains("canceled by transcription control")
        || reason.contains("aborted by cancel request")
}

fn capture_request_execution_facts(
    verified_pack: &VerifiedPack,
    selected_family: &GgmlFamilyAdapterDescriptor,
    resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput,
    execution_lane: crate::models::native_execution_services::ExecutionLaneKey,
) -> Result<crate::models::native_execution_services::ExecutionLaneKey, BackendError> {
    let receipt = crate::models::native_execution_services::current_execution_receipt_collector();
    crate::models::request_execution_receipt::record_request_execution_facts(
        receipt.as_ref(),
        verified_pack,
        selected_family,
        resolved_runtime,
        &execution_lane,
    )
    .map_err(|reason| BackendError::NativeFailClosed { reason })?;
    Ok(execution_lane)
}

// Compact output requires an architecture that qualified both reusable
// graph layouts and a request without full-logit consumers.
pub(super) fn reusable_compact_for_request(
    adapter_id: &str,
    candidate: &ExecutionCandidate,
    options: &GgmlAsrExecutionOptions,
) -> bool {
    crate::arch::OpenAsrArchitectureRegistry::with_builtins()
        .find_by_adapter_id(adapter_id)
        .is_some_and(|row| {
            row.optimization_contract.decoder_reuse
                == crate::arch::OpenAsrDecoderReuse::SerialCpuLlmAndReusableCompact
        })
        && candidate.placement == ExecutionPlacement::FullDevice
        && options.phrase_bias.is_none()
        && match candidate.device.route.provider {
            ExecutionProvider::Cuda => {
                !crate::models::native_execution_services::selection_evidence_requested()
            }
            // Metal scalar reads carry selection evidence, but cannot supply a logits dump.
            ExecutionProvider::Metal => {
                !crate::models::native_execution_services::current_execution_receipt_collector()
                    .is_some_and(|receipt| receipt.captures_full_logits())
            }
            _ => false,
        }
}

/// Builds the request's resolved runtime from the exact candidate route passed
/// by the policy loop. Recomputing it per attempt is required because a retry
/// can change both provider and placement.
pub(super) fn run_dispatch_once(
    dispatch: &GgmlAsrExecutionDispatch,
    execution_services: &Arc<NativeExecutionServices>,
    verified_pack: &VerifiedPack,
    selected_family: &GgmlFamilyAdapterDescriptor,
    candidate: &ExecutionCandidate,
    samples: PcmSlice,
    request_options: GgmlAsrExecutionOptions,
    backend_preference: GgmlAsrBackendPreference,
    resolved_preference: Option<RequestBackendPreference>,
    auto_gpu_policy: crate::ggml_runtime::AutoGpuPolicy,
    execution_context: &Arc<crate::RequestExecutionContext>,
) -> Result<GgmlAsrExecutionResult, BackendError> {
    let runtime_preflight = verified_pack.preflight();
    let reusable_compact =
        reusable_compact_for_request(selected_family.adapter_id, candidate, &request_options);
    let mut consumers =
        decode_logits_consumers_for_options(selected_family.adapter_id, &request_options);
    if reusable_compact && request_options.word_timestamps_forced_for_diarization {
        // Stripped word anchors use token positions, never probabilities.
        consumers = consumers.with_timestamps(false);
    }
    let resolved_runtime = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve_decode(
        resolved_preference,
        auto_gpu_policy,
        crate::models::device_greedy_token::decode_output_contract_for_adapter(
            selected_family.adapter_id,
        ),
        consumers,
        reusable_compact,
    );
    // Qualify the actual CPU tensor layout before recording the plan: the
    // receipt, session key and KV owner must describe the same graph.
    let decoder_reuse = crate::arch::OpenAsrArchitectureRegistry::with_builtins()
        .find_by_model_architecture(selected_family.model_architecture)
        .map(|row| row.optimization_contract.decoder_reuse)
        .unwrap_or_default();
    let tensor_types = || {
        runtime_preflight
            .tensor_index
            .tensors()
            .iter()
            .map(|t| t.ggml_type)
    };
    let resolved_runtime = match decoder_reuse {
        crate::arch::OpenAsrDecoderReuse::SerialCpuLlm
        | crate::arch::OpenAsrDecoderReuse::SerialCpuLlmAndReusableCompact => {
            if resolved_runtime.backend() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
                && resolved_runtime.native_gqa_capability().is_validated()
                && decoder_reuse.admits_cpu_resident_kv(tensor_types())
            {
                resolved_runtime.for_serial_cpu_resident_kv()
            } else {
                resolved_runtime
            }
        }
        crate::arch::OpenAsrDecoderReuse::SerialCpuSeq2Seq => {
            if resolved_runtime.backend() == crate::ggml_runtime::GgmlCpuGraphBackend::Cpu
                && crate::models::graph_runtime_config::default_cpu_owners_enabled()
                && decoder_reuse.admits_cpu_resident_kv(tensor_types())
            {
                resolved_runtime.for_serial_cpu_seq2seq()
            } else {
                resolved_runtime
            }
        }
        crate::arch::OpenAsrDecoderReuse::ProviderDefault => resolved_runtime,
    };
    let execution_lane =
        crate::models::native_execution_services::ExecutionLaneKey::from_candidate(
            candidate,
            resolved_runtime.backend(),
        )
        .map_err(|reason| BackendError::NativeFailClosed {
            reason: reason.to_string(),
        })?;
    let execution_lane = capture_request_execution_facts(
        verified_pack,
        selected_family,
        resolved_runtime,
        execution_lane,
    )?;
    let request_execution_context = Arc::new(
        (**execution_context)
            .clone()
            .with_native_execution_lane(execution_lane),
    );
    let execution_request = GgmlAsrExecutionViewRequest {
        execution_services: Arc::clone(execution_services),
        decoder_state: crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState,
        verified_pack: verified_pack.clone(),
        selected_family: selected_family.clone(),
        prepared_audio: GgmlAsrPreparedAudioView::mono_16khz_shared(samples),
        request_options,
        backend_preference,
        resolved_runtime,
        execution_context: Arc::clone(&request_execution_context),
    };
    let planning_input =
        crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput::for_offline_view_request(
            runtime_preflight,
            &execution_request.prepared_audio,
            &execution_request.request_options,
            execution_request.resolved_runtime.backend(),
        )
        .map_err(|error| dispatch_error_to_backend(error.into(), execution_context))?;
    let decoder_state = dispatch
        .plan_offline_decoder_state(selected_family, &planning_input)
        .map_err(|error| dispatch_error_to_backend(error, execution_context))?;
    let execution_request = GgmlAsrExecutionViewRequest {
        decoder_state,
        ..execution_request
    };
    let result = dispatch
        .execute_view(&execution_request)
        .map_err(|error| dispatch_error_to_backend(error, execution_context))?;
    Ok(result)
}

/// The `core.native.backend` provenance label. Callers must pass the
/// family-resolved backend (`ResolvedFamilyRuntimeInput::resolve`, keyed by
/// this family's `auto_gpu_policy` capability declaration) -- never the
/// generic ungated resolution, which drifts from reality for any family
/// whose policy pins (or platform-scopes) Auto away from a backend, exactly
/// the bug that produced a `core.native.backend:metal` label on a dolphin
/// Auto request that in fact ran entirely on CPU (before dolphin's own gate
/// flipped to GPU-enabled).
pub(super) fn native_runtime_backend_label(backend: GgmlCpuGraphBackend) -> &'static str {
    match backend {
        GgmlCpuGraphBackend::Cpu => "cpu",
        GgmlCpuGraphBackend::Metal => "metal",
        GgmlCpuGraphBackend::Gpu => "gpu",
    }
}

/// Best-effort quant tag for the `stage=request_context` log line without a
/// second GGUF/metadata read. The resolved request model ref is authoritative
/// for current content-addressed installs; their path parent is a SHA-256
/// digest, never a quant tag. The parent-directory fallback exists only for
/// legacy `<model>/<quant>/<pack>.oasr` layouts and is accepted when it is a
/// known quant token. Arbitrary path segments become `"unknown"` rather than
/// fabricated telemetry.
pub(super) fn quant_tag_for_log(requested_model_id: &str, runtime_pack_path: &Path) -> String {
    let from_request_tag = parse_model_ref(requested_model_id)
        .ok()
        .and_then(|reference| reference.tag);
    let from_parent_dir = runtime_pack_path
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str());
    for candidate in [from_request_tag.as_deref(), from_parent_dir]
        .into_iter()
        .flatten()
    {
        let canonical = crate::canonical_quant_tag(candidate);
        if matches!(canonical, "f32" | "fp16" | "q8_0" | "q4_k" | "q3_k") {
            return canonical.to_string();
        }
    }
    "unknown".to_string()
}
