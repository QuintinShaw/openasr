//! Frontend, input preparation and weight layout shared by FunASR SAN-M encoders.
//! The block math and graph capacity remain in `nn::encoder`.

use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};
use crate::models::graph_runtime_config::{
    ModelMetalRuntimeOverrides, configure_model_runtime_graph_config_from_env,
};

#[path = "sanm_support/frontend.rs"]
pub(crate) mod frontend;
#[path = "sanm_support/input.rs"]
pub(crate) mod input;
#[path = "sanm_support/weights.rs"]
pub(crate) mod weights;

pub(crate) fn sanm_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    configure_model_runtime_graph_config_from_env(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
        ModelMetalRuntimeOverrides {
            default_use_scheduler_when_unset: None,
            default_n_threads_when_unset: None,
        },
    )
}
