use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphThreadingWorkload};
use crate::models::graph_runtime_config::{
    ModelMetalRuntimeOverrides, configure_model_runtime_graph_config_from_env,
    has_explicit_thread_override,
};

const OPENASR_XASR_SPECULATIVE_BLANK_BATCH: &str = "OPENASR_XASR_SPECULATIVE_BLANK_BATCH";

/// Right-sized from the measured full-encoder forward graph (~11.1k nodes /
/// ~12.4k tensors for the streaming chunk window). The graph topology is
/// architecture-bound (layers x ops-per-layer), not sequence-length-bound —
/// longer audio grows tensor dimensions, not the op count — so the node count
/// stays ~constant across inputs. 16,384 is the next power of two above the
/// measured node count. The previous 65,536 / 2,000,000 over-reserved the
/// cgraph object and inflated both PeakWorkingSet and per-step ggml_reset.
pub(super) const FULL_ENCODER_GRAPH_SIZE: usize = 16_384;

/// The stateless predictor and fused encoder-projection/joiner use two tiny
/// persistent graphs, plus one optional blank-prefix batch graph on validated
/// discrete GPUs. Keep their runner independent from the 65k-node streaming
/// encoder so the head does not inherit another full-encoder metadata context.
pub(super) const DEVICE_HEAD_GRAPH_SIZE: usize = 64;

/// The encoder-embed prepared graph is intentionally isolated from the much
/// larger Zipformer layer graph. Its frozen topology currently has 87 native
/// nodes; 2,048 leaves over 20x headroom while avoiding a second pair of
/// full-encoder metadata contexts for the dedicated runner and session.
pub(super) const ENCODER_EMBED_GRAPH_SIZE: usize = 2_048;

pub(super) fn xasr_zipformer_encoder_embed_graph_config(
    mut config: GgmlCpuGraphConfig,
) -> GgmlCpuGraphConfig {
    config.graph_size = ENCODER_EMBED_GRAPH_SIZE;
    config.context_bytes = GgmlCpuGraphConfig::metadata_context_bytes(config.graph_size);
    config
}

/// Auto prefers the accelerator on the generic GPU lane (HIP/CUDA/Vulkan),
/// and only falls back to CPU when no accelerator is present or the request
/// targets Apple Silicon Metal specifically (see below). An explicit
/// `execution_target=cpu` or `=accelerated` always wins (the gate only ever
/// pins Auto, never overrides an explicit preference).
///
/// The earlier CPU-pinned Auto default predates the encoder-weight-placement
/// fix (#139): the streaming encoder's weights were pinned off the GPU
/// buffer, so a Metal request never actually offloaded the encoder and paid
/// GPU dispatch overhead on a per-chunk graph too small to amortize it -- a
/// net loss measured on the M1 host. With weights correctly placed so the
/// encoder truly resides on the GPU buffer, a first re-measurement put Metal
/// at parity-to-faster than CPU, but a later, cleaner platform audit found
/// Metal itself still 1.97x *slower* than CPU end-to-end (dispatch-bound: a
/// 29-frame chunk graph rebuilt/dispatched every hop is too small to amortize
/// Metal's per-dispatch overhead) while the generic GPU lane was never
/// re-measured to regress. `auto_gpu_policy = ExceptMetal` reflects that:
/// Auto now falls back to CPU on Apple Silicon Metal specifically while
/// leaving CUDA/HIP/Vulkan untouched (this remains the *final* form for the
/// streaming path -- unlike moonshine's decode-graph fix, there's no known
/// architectural fix for a chunk graph this small being dispatch-bound on
/// Metal). An explicit `--backend metal` request still gets Metal. Backend
/// choice only ever changes which backend Auto picks, never correctness:
/// output stays byte-identical between CPU and Metal.
///
pub(crate) fn xasr_zipformer_encoder_graph_config(
    backend: GgmlCpuGraphBackend,
) -> GgmlCpuGraphConfig {
    // `backend` is resolved by whoever built this request (this
    // architecture's `auto_gpu_policy = ExceptMetal`), so the base config
    // below already reflects the gate -- no separate re-check needed.
    xasr_zipformer_encoder_graph_config_with_overrides(
        configure_model_runtime_graph_config_from_env(
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
            ModelMetalRuntimeOverrides {
                default_use_scheduler_when_unset: None,
                default_n_threads_when_unset: None,
            },
        ),
        has_explicit_thread_override(),
    )
}

pub(crate) fn xasr_zipformer_device_head_graph_config(
    backend: GgmlCpuGraphBackend,
) -> GgmlCpuGraphConfig {
    let mut config = configure_model_runtime_graph_config_from_env(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
        ModelMetalRuntimeOverrides {
            default_use_scheduler_when_unset: Some(false),
            default_n_threads_when_unset: Some(1),
        },
    );
    config.set_graph_node_capacity(DEVICE_HEAD_GRAPH_SIZE);
    // The predictor and joiner alternate on a shared runner. A scheduler
    // reset can discard an encoder frame already staged for the joiner.
    // Both the device head and the strict CPU graph support direct execution.
    config.use_scheduler = false;
    config
}

pub(crate) fn xasr_zipformer_speculative_blank_batch(backend: GgmlCpuGraphBackend) -> bool {
    let raw = std::env::var(OPENASR_XASR_SPECULATIVE_BLANK_BATCH).ok();
    let preference = crate::ggml_runtime::request_backend_override();
    xasr_zipformer_speculative_blank_batch_with_inputs(
        backend,
        preference.as_ref(),
        crate::models::native_execution_services::current_execution_placement(),
        raw.as_deref(),
    )
}

fn xasr_zipformer_speculative_blank_batch_with_inputs(
    backend: GgmlCpuGraphBackend,
    preference: Option<&crate::ggml_runtime::RequestBackendPreference>,
    placement: Option<crate::device::execution_policy::ExecutionPlacement>,
    raw: Option<&str>,
) -> bool {
    let validated_discrete_gpu = backend == GgmlCpuGraphBackend::Gpu
        && placement == Some(crate::device::execution_policy::ExecutionPlacement::FullDevice)
        && matches!(
            crate::ggml_runtime::proven_discrete_gpu_provider(preference),
            Some(
                crate::device::execution_route::ExecutionProvider::Cuda
                    | crate::device::execution_route::ExecutionProvider::Hip
                    | crate::device::execution_route::ExecutionProvider::Vulkan
            )
        );
    validated_discrete_gpu && crate::ggml_runtime::env_toggle_with_raw(None, raw, true)
}

/// Pure encoder-graph policy: env-derived inputs are dependency-injected so this
/// can be unit-tested without mutating process-global env (which races across
/// the parallel test runner). Mirrors the cohere `*_with_overrides` idiom.
fn xasr_zipformer_encoder_graph_config_with_overrides(
    mut config: GgmlCpuGraphConfig,
    has_explicit_thread_override: bool,
) -> GgmlCpuGraphConfig {
    config.set_graph_node_capacity(config.graph_size.max(FULL_ENCODER_GRAPH_SIZE));
    // X-ASR uses depthwise conv (CONV_2D_DW) in the encoder-embed and conv_module
    // paths. The Metal backend has no fused CONV_2D_DW kernel, and a scheduler
    // CPU-fallback can't move the op because the prepared graph's tensors are
    // pre-allocated to the GPU buffer. Instead the graph builder emits the
    // im2col-based depthwise conv (Metal-native) on GPU-class backends, so the
    // whole encoder runs on the resolved single GPU backend with no scheduler.
    // Auto-mode backend policy is resolved before this function; a family graph
    // config must never reinterpret that resolved request contract.
    // A strict CPU trace also uses the graph head. Keep the encoder and
    // head on the same scheduler mode for the whole request.
    if config.backend.is_gpu_class()
        || crate::models::native_execution_services::selection_evidence_requested()
    {
        config.use_scheduler = false;
    }
    // The streaming encoder runs a small (29-frame) chunk graph per hop, so it is
    // latency-bound and oversubscription-sensitive like an autoregressive
    // decoder, not a wide batched encoder. A single-host thread sweep on this
    // 8-core machine put the `Decoder` profile (4 threads) well ahead of the
    // `EncoderPrelude` profile (7 threads) — do not widen without a fresh sweep.
    if !has_explicit_thread_override && config.backend == GgmlCpuGraphBackend::Cpu {
        config.n_threads = GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            GgmlCpuGraphBackend::Cpu,
            GgmlCpuGraphThreadingWorkload::Decoder,
        );
    }
    config
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::execution_policy::ExecutionPlacement;
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };
    use crate::ggml_runtime::RequestBackendPreference;

    fn base_with(backend: GgmlCpuGraphBackend, n_threads: Option<usize>) -> GgmlCpuGraphConfig {
        GgmlCpuGraphConfig {
            backend,
            n_threads,
            use_scheduler: backend.is_gpu_class(),
            ..GgmlCpuGraphConfig::conservative_default()
        }
    }

    fn exact_route(provider: ExecutionProvider) -> RequestBackendPreference {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::NotExactlyAddressable {
                reason: "xasr speculative blank policy fixture",
            },
        })
    }

    #[test]
    fn speculative_blank_batch_is_default_on_only_for_exact_full_device_discrete_gpu() {
        for provider in [
            ExecutionProvider::Cuda,
            ExecutionProvider::Hip,
            ExecutionProvider::Vulkan,
        ] {
            let preference = exact_route(provider);
            assert!(xasr_zipformer_speculative_blank_batch_with_inputs(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                None,
            ));
            assert!(!xasr_zipformer_speculative_blank_batch_with_inputs(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                Some("0"),
            ));
        }

        for provider in [
            ExecutionProvider::Metal,
            ExecutionProvider::Accelerator,
            ExecutionProvider::Unknown,
        ] {
            let preference = exact_route(provider);
            assert!(!xasr_zipformer_speculative_blank_batch_with_inputs(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                Some("1"),
            ));
        }
        let cuda = exact_route(ExecutionProvider::Cuda);
        assert!(!xasr_zipformer_speculative_blank_batch_with_inputs(
            GgmlCpuGraphBackend::Gpu,
            Some(&cuda),
            Some(ExecutionPlacement::Hybrid),
            Some("1"),
        ));
        assert!(!xasr_zipformer_speculative_blank_batch_with_inputs(
            GgmlCpuGraphBackend::Cpu,
            Some(&cuda),
            Some(ExecutionPlacement::FullDevice),
            Some("1"),
        ));
    }

    #[test]
    fn config_reserves_full_encoder_graph_capacity() {
        let config = xasr_zipformer_encoder_graph_config_with_overrides(
            base_with(GgmlCpuGraphBackend::Cpu, None),
            false,
        );
        assert!(config.graph_size >= FULL_ENCODER_GRAPH_SIZE);
        assert!(
            config.context_bytes
                >= GgmlCpuGraphConfig::metadata_context_bytes(FULL_ENCODER_GRAPH_SIZE)
        );
    }

    #[test]
    fn full_encoder_contexts_stay_within_cpu_commit_budget() {
        // Regression guard for the CPU-transcription OOM: the embed runner, the
        // full-encoder runner, and both persistent graph sessions each allocate
        // one no_alloc metadata context at the same time. `ggml_init` always
        // mallocs the full `mem_size` even with `no_alloc=true`, so the pre-fix
        // 2 GiB contexts tripped `_aligned_malloc` -> NULL -> GGML_ASSERT. The
        // embed pair is right-sized independently from the full graph pair.
        let config = xasr_zipformer_encoder_graph_config_with_overrides(
            base_with(GgmlCpuGraphBackend::Cpu, None),
            false,
        );
        let embed = xasr_zipformer_encoder_embed_graph_config(config);
        assert_eq!(embed.graph_size, ENCODER_EMBED_GRAPH_SIZE);
        assert_eq!(
            embed.context_bytes,
            GgmlCpuGraphConfig::metadata_context_bytes(ENCODER_EMBED_GRAPH_SIZE)
        );
        // Four coexisting contexts must stay well under a CPU commit budget...
        assert!(config.context_bytes * 2 + embed.context_bytes * 2 < 256 * 1024 * 1024);
        // ...while still covering the measured 11.1k-node graph (~4-6 MiB of
        // no_alloc metadata) without the old 65,536-node over-reserve.
        assert!(config.context_bytes > 4 * 1024 * 1024);
        assert!(config.context_bytes < 16 * 1024 * 1024);
    }

    #[test]
    fn gpu_encoder_keeps_the_resolved_single_gpu_backend() {
        let config = xasr_zipformer_encoder_graph_config_with_overrides(
            base_with(GgmlCpuGraphBackend::Metal, None),
            false,
        );

        // GPU runs single-backend (im2col depthwise conv is Metal-native), so no
        // multi-backend scheduler / CPU fallback.
        assert_eq!(config.backend, GgmlCpuGraphBackend::Metal);
        assert!(!config.use_scheduler);
    }

    #[test]
    fn config_uses_chunk_friendly_cpu_threads_when_unset() {
        let config = xasr_zipformer_encoder_graph_config_with_overrides(
            base_with(GgmlCpuGraphBackend::Cpu, None),
            false,
        );

        assert_eq!(
            config.n_threads,
            GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
                GgmlCpuGraphBackend::Cpu,
                GgmlCpuGraphThreadingWorkload::Decoder,
            )
        );
    }

    #[test]
    fn config_keeps_explicit_cpu_threads() {
        let config = xasr_zipformer_encoder_graph_config_with_overrides(
            base_with(GgmlCpuGraphBackend::Cpu, Some(2)),
            true,
        );

        assert_eq!(config.n_threads, Some(2));
    }
}
