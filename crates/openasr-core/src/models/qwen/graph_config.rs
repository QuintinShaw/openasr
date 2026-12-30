use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphThreadingWorkload};
use crate::models::graph_runtime_config::has_explicit_thread_override;
use crate::nn::causal_lm::qwen_runtime_graph_config;

/// Graph config for the audio-encoder runner. The encoder runs the whole
/// utterance's conformer stack as one graph call with wide per-layer
/// parallelism (many independent frames / attention heads) -- the same shape
/// as firered-aed's encoder, which is why it takes the same `EncoderPrelude`
/// tier (see `firered_aed::graph_config::firered_encoder_graph_config` for
/// the precedent this mirrors). Unlike the decode path below, there is no
/// per-token reuse here: one call per chunk, so maximizing threads for that
/// one call is a clear win, not a per-step overhead trade-off.
pub(crate) fn qwen_encoder_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    let mut config = qwen_runtime_graph_config(backend);
    if !has_explicit_thread_override() {
        config.n_threads = GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            config.backend,
            GgmlCpuGraphThreadingWorkload::EncoderPrelude,
        );
    }
    config
}
