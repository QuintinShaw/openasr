use super::*;

/// Only executors with a shared decoder accept wider longform slice batches.
const SLICE_PIPELINE_MAX_WIDTH: usize = 2;

/// Leave headroom for the OS and other work when sizing files or slices.
pub(super) const OFFLINE_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

/// Minimum per-lane budget for activations and private state.
const OFFLINE_MIN_LANE_BYTES: u64 = 256 * 1024 * 1024;

fn slice_pipeline_explicit_width() -> Option<usize> {
    std::env::var("OPENASR_SLICE_PIPELINE_WIDTH")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
}

/// Serial decoding preserves request-level carry. As before, forcing width
/// above one explicitly accepts independent slices and records dropped carry.
pub(super) fn slice_pipeline_requested_width(
    carry_prompt_mode: LongformPromptCarryMode,
    shared_limit: Option<usize>,
) -> usize {
    if crate::models::native_execution_services::current_file_batch_width().is_some() {
        return 1;
    }
    if let Some(explicit) = slice_pipeline_explicit_width() {
        return explicit.clamp(1, shared_limit.unwrap_or(SLICE_PIPELINE_MAX_WIDTH).max(1));
    }
    match carry_prompt_mode {
        LongformPromptCarryMode::Disabled
        | LongformPromptCarryMode::Text
        | LongformPromptCarryMode::TokenHistory => 1,
    }
}

/// Bound an offline window by its owner contract and the live memory
/// estimate. One job still goes through normal allocation and admission.
pub(super) fn offline_capped_width(
    requested_width: usize,
    limit: usize,
    available_bytes: Option<u64>,
    per_worker_bytes: u64,
    reserve_bytes: u64,
) -> usize {
    let ceiling = requested_width.min(limit);
    let Some(available) = available_bytes else {
        return 1;
    };
    let fits = available
        .saturating_sub(reserve_bytes)
        .checked_div(per_worker_bytes)
        .unwrap_or(0);
    (fits.min(ceiling as u64) as usize).max(1)
}

/// CPU and Metal share host resources. Only discrete devices can use a
/// wider default if the carry policy permits one. Explicit widths remain
/// subject to the same memory and ownership limits on every provider.
pub(super) fn slice_pipeline_default_provider_width(
    requested_width: usize,
    provider: crate::ExecutionProvider,
) -> usize {
    match provider {
        crate::ExecutionProvider::Cuda
        | crate::ExecutionProvider::Hip
        | crate::ExecutionProvider::Vulkan => requested_width,
        crate::ExecutionProvider::Cpu
        | crate::ExecutionProvider::Metal
        | crate::ExecutionProvider::Accelerator
        | crate::ExecutionProvider::Unknown => 1,
    }
}

/// A silent slice may be suppressed later. The plan length is an upper bound.
pub(super) fn effective_slice_pipeline_width(
    requested_width: usize,
    slices: &[crate::longform::AudioSlice],
    runtime_preflight: &GgufRuntimeSourcePreflight,
    execution_plan: &ExecutionPlan,
    batching: OfflineBatching,
) -> usize {
    let requested_width = if slice_pipeline_explicit_width().is_some() {
        requested_width
    } else {
        execution_plan
            .candidates()
            .first()
            .map(|candidate| {
                slice_pipeline_default_provider_width(
                    requested_width,
                    candidate.device.route.provider,
                )
            })
            .unwrap_or(1)
    };
    if requested_width <= 1 || slices.len() <= 1 {
        return 1;
    }
    offline_capacity(
        requested_width.min(slices.len()),
        runtime_preflight,
        execution_plan,
        batching,
    )
}

pub(super) fn accepts_file_calibration(
    request: &TranscriptionRequest,
    emits_punctuation: Option<bool>,
) -> bool {
    super::super::plain_file_request(request)
        && request
            .language
            .as_deref()
            .is_none_or(|lang| lang.eq_ignore_ascii_case("auto"))
        && request.task.unwrap_or_default() == crate::TranscriptionTask::Transcribe
        && request.inference_threads.is_none()
        && !should_run_punctuation_stage(request.punctuate, emits_punctuation)
}

/// Resolve the same verified pack and candidate policy as a single request.
/// A missing observation or unsupported executor cannot increase concurrency.
pub(in super::super) fn file_batch_width(
    services: &NativeExecutionServices,
    request: &TranscriptionRequest,
    pack: &VerifiedPack,
    requested: usize,
) -> Result<usize, BackendError> {
    if requested <= 1 || slice_pipeline_explicit_width().is_some_and(|n| n > 1) {
        return Ok(1);
    }
    let preflight = pack.preflight();
    let family = validate_runtime_source_and_select_adapter(
        normalize_and_validate_model_id(request)?,
        pack,
        &selection_metadata_from_gguf(&preflight.metadata),
    )?;
    let mut plan = resolve_native_execution_plan(
        services,
        &family,
        request_execution_intent(request.execution_target.clone()),
    )?;
    let mut width = requested;
    if let Some(hint) = request.execution_context.file_preference.as_ref() {
        let matched = accepts_file_calibration(
            request,
            emits_punctuation_for_model_architecture(family.model_architecture),
        ) && plan.prefer_measured_file_route(hint, pack.content_id());
        if let Some(jobs) = hint.automatic_jobs {
            if !matched {
                return Ok(1);
            }
            width = width.min(usize::from(jobs).max(1));
        }
    }
    let batching = offline_batching(services, &family, preflight, &plan);
    Ok(offline_capacity(width, preflight, &plan, batching))
}

pub(super) fn offline_batching(
    services: &NativeExecutionServices,
    family: &GgmlFamilyAdapterDescriptor,
    preflight: &GgufRuntimeSourcePreflight,
    plan: &ExecutionPlan,
) -> OfflineBatching {
    let key = plan
        .candidates()
        .first()
        .and_then(|candidate| offline_weight_key(services, preflight, candidate));
    services
        .offline_dispatch()
        .offline_batching(family, key.as_ref())
}

pub(super) fn offline_weight_key(
    services: &NativeExecutionServices,
    preflight: &GgufRuntimeSourcePreflight,
    candidate: &ExecutionCandidate,
) -> Option<crate::models::ggml_asr_executor::OfflineWeightKey> {
    let lane = candidate_execution_lane(candidate)?;
    // Planning precedes candidate entry. Match checkout's service scope
    // even when this thread is currently serving a different client.
    let _scope = crate::models::native_execution_services::install_native_execution_scope(
        services.scope_id(),
    );
    let pack = crate::models::runtime_cache_coordinator::PackContentKey::for_runtime_source(
        preflight.runtime_source(),
    );
    Some((pack, lane))
}

impl NativeExecutionServices {
    /// Estimate a cold file window for an already eligible device, without
    /// loading a pack or reserving memory. The executor checks the live budget
    /// again against the verified mapping and its actual weight residency.
    pub fn preview_file_capacity(
        &self,
        model: &crate::CatalogModel,
        pack_bytes: u64,
        device: &crate::EnumeratedComputeDevice,
        host_free: Option<u64>,
    ) -> usize {
        let Some(family) = Self::preview_file_family(model) else {
            return 1;
        };
        if pack_bytes == 0 || slice_pipeline_explicit_width().is_some_and(|n| n > 1) {
            return 1;
        }
        let batching = self.offline_dispatch().offline_batching(&family, None);
        let free = crate::device::execution_policy::memory_snapshot(device)
            .and_then(|m| m.normalized().ok())
            .map(|m| m.free_bytes);
        let available = offline_available_bytes(device.provider, host_free, free);
        bounded_offline_window(batching, batching.file_limit(), pack_bytes, available)
    }
}

fn offline_capacity(
    requested: usize,
    preflight: &GgufRuntimeSourcePreflight,
    plan: &ExecutionPlan,
    batching: OfflineBatching,
) -> usize {
    let Some(first) = plan.candidates().first() else {
        return 1;
    };
    let device = first
        .device
        .memory
        .and_then(|m| m.normalized().ok())
        .map(|m| m.free_bytes);
    let host = crate::host::host_available_memory_bytes();
    let available = offline_available_bytes(first.device.route.provider, host, device);
    // Use the verified mapping. A fresh stat could see a different generation.
    let pack = preflight.runtime_source.byte_len();
    let width = bounded_offline_window(batching, requested, pack, available);
    crate::stage_timing::log_detail_event(
        "native_transcribe",
        format_args!(
            "stage=offline_window mode={batching:?} requested={requested} capacity={width} host_bytes={host:?} available_bytes={available:?} pack_bytes={pack}"
        ),
    );
    width
}

/// Physical budgets overlap on unified memory. Dedicated routes need a
/// measurement of both domains. Unknown capacity never raises concurrency.
pub(super) fn offline_available_bytes(
    provider: ExecutionProvider,
    host: Option<u64>,
    device: Option<u64>,
) -> Option<u64> {
    let host = host?;
    match provider {
        ExecutionProvider::Cpu | ExecutionProvider::Metal => Some(host.min(device.unwrap_or(host))),
        ExecutionProvider::Cuda | ExecutionProvider::Hip | ExecutionProvider::Vulkan => {
            Some(host.min(device?))
        }
        ExecutionProvider::Accelerator | ExecutionProvider::Unknown => None,
    }
}

pub(super) fn bounded_offline_window(
    batching: OfflineBatching,
    requested: usize,
    pack_bytes: u64,
    available: Option<u64>,
) -> usize {
    let pack = pack_bytes.max(OFFLINE_MIN_LANE_BYTES);
    // Reuse only applies to equivalent actor keys. Different capacities or
    // placements can still need independent actors. Only a shared decoder
    // guarantees one binding. The allocator always rechecks the actual quote.
    let (per_worker, reserve) = match batching {
        OfflineBatching::Serial => return 1,
        OfflineBatching::Pooled | OfflineBatching::CapacityKeyed => (pack, OFFLINE_RESERVE_BYTES),
        OfflineBatching::SharedDecoder { resident, .. } => (
            OFFLINE_MIN_LANE_BYTES,
            OFFLINE_RESERVE_BYTES.saturating_add(if resident { 0 } else { pack }),
        ),
    };
    offline_capped_width(
        requested,
        batching.file_limit(),
        available,
        per_worker,
        reserve,
    )
}
