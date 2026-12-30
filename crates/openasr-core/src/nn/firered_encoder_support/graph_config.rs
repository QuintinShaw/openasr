//! FireRed encoder graph policy shared by AED and LLM.

use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphThreadingWorkload};
use crate::models::graph_runtime_config::{
    ModelMetalRuntimeOverrides, configure_model_runtime_graph_config_from_env,
    has_explicit_thread_override,
};

const FIRERED_ENCODER_GRAPH_SIZE: usize = 32_768;

/// Shared base for both stages: everything except the Metal scheduler
/// default, which the encoder and decoder set independently for decode-graph reuse.
pub(crate) fn firered_runtime_graph_config_with_scheduler_default(
    backend: GgmlCpuGraphBackend,
    default_use_scheduler_when_unset: Option<bool>,
) -> GgmlCpuGraphConfig {
    configure_model_runtime_graph_config_from_env(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
        ModelMetalRuntimeOverrides {
            default_use_scheduler_when_unset,
            default_n_threads_when_unset: Some(1),
        },
    )
}

pub(crate) fn firered_encoder_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    // `no_alloc` metadata context sized from the actual node count (see
    // `GgmlCpuGraphConfig::metadata_context_bytes`); previously a flat
    // hardcoded 512 MiB per cached encoder runtime (formerly held in the
    // thread-local cache that `executor.rs` replaced with admitted actors).
    //
    // Preserve the scheduler as the family-local default for CPU/Auto graph
    // construction. An active FullDevice candidate overrides it at the shared
    // placement/runner boundary because ggml's scheduler requires a CPU
    // fallback participant.
    let mut config = firered_runtime_graph_config_with_scheduler_default(backend, Some(true));
    config.graph_size = config.graph_size.max(FIRERED_ENCODER_GRAPH_SIZE);
    config.context_bytes = config
        .context_bytes
        .max(GgmlCpuGraphConfig::metadata_context_bytes(
            config.graph_size,
        ));
    if !has_explicit_thread_override() {
        config.n_threads = GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            config.backend,
            GgmlCpuGraphThreadingWorkload::EncoderPrelude,
        );
    }
    config
}
