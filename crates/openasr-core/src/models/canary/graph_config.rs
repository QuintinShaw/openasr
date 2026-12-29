//! Shared runtime placement and threading configuration for both CANARY stages.

use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};
use crate::models::graph_runtime_config::{
    ModelMetalRuntimeOverrides, configure_model_runtime_graph_config_from_env,
};

fn canary_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    configure_model_runtime_graph_config_from_env(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
        ModelMetalRuntimeOverrides::default(),
    )
}

pub(crate) fn canary_encoder_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    canary_graph_config(backend)
}

pub(crate) fn canary_decoder_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    canary_graph_config(backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_and_decoder_preserve_the_resolved_backend() {
        for backend in [GgmlCpuGraphBackend::Cpu, GgmlCpuGraphBackend::Metal] {
            let encoder = canary_encoder_graph_config(backend);
            let decoder = canary_decoder_graph_config(backend);
            assert_eq!(encoder.backend, backend);
            assert_eq!(decoder.backend, backend);
            assert_eq!(encoder.use_scheduler, decoder.use_scheduler);
            assert_eq!(encoder.n_threads, decoder.n_threads);
        }
    }
}
