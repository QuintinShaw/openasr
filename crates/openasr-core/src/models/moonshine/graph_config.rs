use crate::device::execution_policy::ExecutionPlacement;
use crate::device::execution_route::ExecutionProvider;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphThreadingWorkload};
use crate::models::graph_runtime_config::{
    ModelMetalRuntimeOverrides, configure_model_runtime_graph_config_from_env,
    has_explicit_thread_override,
};

const OPENASR_MOONSHINE_ENABLE_DECODER_GPU: &str = "OPENASR_MOONSHINE_ENABLE_DECODER_GPU";
/// Tiny/base encoder+decoder cgraphs stay under 2k nodes. A 16_384 floor
/// would still force a Zipformer-scale metadata reservation; 4096 is cgraph
/// headroom and `metadata_context_bytes` keeps that bump at 1 MiB.
const MOONSHINE_GRAPH_NODE_CAPACITY: usize = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MoonshineGraphConfigIdentity {
    pub(crate) context_bytes: usize,
    pub(crate) graph_size: usize,
    pub(crate) n_threads: Option<usize>,
    pub(crate) backend: GgmlCpuGraphBackend,
    pub(crate) use_scheduler: bool,
}

pub(crate) fn moonshine_graph_config_identity(
    config: GgmlCpuGraphConfig,
) -> MoonshineGraphConfigIdentity {
    MoonshineGraphConfigIdentity {
        context_bytes: config.context_bytes,
        graph_size: config.graph_size,
        n_threads: config.n_threads,
        backend: config.backend,
        use_scheduler: config.use_scheduler,
    }
}

/// Shared base for both stages: everything except the scheduler default,
/// which the encoder and decoder now set independently (see
/// [`moonshine_encoder_graph_config`] / [`moonshine_decoder_graph_config`]).
fn moonshine_runtime_graph_config_with_scheduler_default(
    backend: GgmlCpuGraphBackend,
    default_use_scheduler_when_unset: Option<bool>,
) -> GgmlCpuGraphConfig {
    let mut config = configure_model_runtime_graph_config_from_env(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
        ModelMetalRuntimeOverrides {
            default_use_scheduler_when_unset,
            default_n_threads_when_unset: Some(1),
        },
    );
    // The request-resolved backend is authoritative for this family. An
    // ambient placement override may not silently turn an already-selected
    // accelerator into a CPU graph; the decoder's explicit Vulkan hybrid
    // policy below is the only intentional stage-local downgrade.
    if backend.is_gpu_class() && config.backend == GgmlCpuGraphBackend::Cpu {
        config.backend = backend;
        config.use_scheduler = false;
    }
    config
}

/// Moonshine's waveform preparation and token handling stay on the host, while
/// the neural encoder and decoder are complete device graphs. Bind those graphs
/// to the exact accelerator lane selected by policy; FullDevice also removes
/// ggml's mandatory CPU scheduler fallback.
fn apply_moonshine_neural_graph_placement(config: GgmlCpuGraphConfig) -> GgmlCpuGraphConfig {
    if config.backend.is_gpu_class() {
        crate::models::graph_runtime_config::apply_execution_placement(
            config,
            ExecutionPlacement::FullDevice,
        )
    } else {
        config
    }
}

pub(crate) fn moonshine_encoder_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    // Resolve operator and thread defaults before narrowing the neural graph to
    // its device-complete placement below.
    let mut config = moonshine_runtime_graph_config_with_scheduler_default(backend, Some(true));
    config.set_graph_node_capacity(MOONSHINE_GRAPH_NODE_CAPACITY);
    if !has_explicit_thread_override() {
        config.n_threads = GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            config.backend,
            GgmlCpuGraphThreadingWorkload::EncoderPrelude,
        );
    }
    apply_moonshine_neural_graph_placement(config)
}

/// Keep decoder placement separate from encoder placement. v0.1.36 ran the
/// Moonshine decoder on Vulkan; a CPU-decoder Hybrid default duplicated host
/// weights and missed that PeakWorkingSet. Exact Vulkan still allows
/// `OPENASR_MOONSHINE_ENABLE_DECODER_GPU=0` as a diagnostic opt-out. A
/// FullDevice candidate must not be rewritten to CPU; the request placement
/// owns that decision.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn moonshine_decoder_graph_config(
    backend: GgmlCpuGraphBackend,
    provider: Option<ExecutionProvider>,
) -> GgmlCpuGraphConfig {
    moonshine_decoder_graph_config_with_placement(backend, provider, None)
}

pub(crate) fn moonshine_decoder_graph_config_with_placement(
    backend: GgmlCpuGraphBackend,
    provider: Option<ExecutionProvider>,
    placement: Option<ExecutionPlacement>,
) -> GgmlCpuGraphConfig {
    let mut config = moonshine_runtime_graph_config_with_scheduler_default(backend, None);
    // Linux has no secondary CPU scheduler participants. Keep building fresh
    // graphs but let the direct runner reuse its grow-to-fit step buffer.
    #[cfg(target_os = "linux")]
    if backend == GgmlCpuGraphBackend::Cpu
        && config.backend == GgmlCpuGraphBackend::Cpu
        && std::env::var_os(GgmlCpuGraphConfig::USE_SCHEDULER_ENV).is_none()
    {
        config.use_scheduler = false;
    }
    let keep_full_device_decoder = placement == Some(ExecutionPlacement::FullDevice);
    if config.backend.is_gpu_class()
        && !keep_full_device_decoder
        && !decoder_gpu_enabled(config.backend, provider)
    {
        config.backend = GgmlCpuGraphBackend::Cpu;
        config.use_scheduler = false;
    }
    if !has_explicit_thread_override() {
        config.n_threads = GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            config.backend,
            GgmlCpuGraphThreadingWorkload::Decoder,
        );
    }
    apply_moonshine_neural_graph_placement(config)
}

fn decoder_gpu_enabled(backend: GgmlCpuGraphBackend, provider: Option<ExecutionProvider>) -> bool {
    let gpu_raw = std::env::var(OPENASR_MOONSHINE_ENABLE_DECODER_GPU).ok();
    decoder_gpu_enabled_with_inputs(backend, gpu_raw.as_deref(), provider)
}

fn decoder_gpu_enabled_with_inputs(
    backend: GgmlCpuGraphBackend,
    gpu_raw: Option<&str>,
    provider: Option<ExecutionProvider>,
) -> bool {
    let exact_vulkan =
        backend == GgmlCpuGraphBackend::Gpu && provider == Some(ExecutionProvider::Vulkan);
    if exact_vulkan {
        crate::ggml_runtime::env_toggle_with_raw(None, gpu_raw, true)
    } else {
        // FullDevice providers must not be silently rewritten into a CPU
        // decoder by a stage-local setting.
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::graph_runtime_config::install_request_inference_threads_override;

    fn with_decoder_env<T>(gpu: Option<&str>, run: impl FnOnce() -> T) -> T {
        crate::test_process_env::with_test_process_env(
            [(
                OPENASR_MOONSHINE_ENABLE_DECODER_GPU,
                gpu.map(std::ffi::OsString::from),
            )],
            run,
        )
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_cpu_decoder_defaults_to_direct_unless_scheduler_requested() {
        for (setting, expected) in [(None, false), (Some("1"), true), (Some("0"), false)] {
            crate::test_process_env::with_test_process_env(
                [(
                    GgmlCpuGraphConfig::USE_SCHEDULER_ENV,
                    setting.map(std::ffi::OsString::from),
                )],
                || {
                    let cpu = GgmlCpuGraphBackend::Cpu;
                    assert_eq!(
                        moonshine_decoder_graph_config(cpu, None).use_scheduler,
                        expected
                    );
                    assert_eq!(
                        moonshine_encoder_graph_config(cpu).use_scheduler,
                        setting != Some("0")
                    );
                },
            );
        }
    }

    #[test]
    fn full_device_keeps_moonshine_neural_graphs_on_device() {
        let mut config =
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Metal);
        config.use_scheduler = true;
        assert!(!apply_moonshine_neural_graph_placement(config).use_scheduler);

        let mut cpu =
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Cpu);
        cpu.use_scheduler = true;
        assert!(apply_moonshine_neural_graph_placement(cpu).use_scheduler);
    }

    #[test]
    fn encoder_and_decoder_preserve_the_resolved_metal_backend() {
        assert_eq!(
            moonshine_encoder_graph_config(GgmlCpuGraphBackend::Metal).backend,
            GgmlCpuGraphBackend::Metal
        );
        assert_eq!(
            moonshine_decoder_graph_config(GgmlCpuGraphBackend::Metal, None).backend,
            GgmlCpuGraphBackend::Metal
        );
    }

    #[test]
    fn exact_vulkan_graph_config_defaults_decoder_to_gpu() {
        with_decoder_env(None, || {
            let config = moonshine_decoder_graph_config(
                GgmlCpuGraphBackend::Gpu,
                Some(crate::device::execution_route::ExecutionProvider::Vulkan),
            );
            assert_eq!(config.backend, GgmlCpuGraphBackend::Gpu);
            assert!(!config.use_scheduler);
        });
    }

    #[test]
    fn exact_vulkan_env_can_opt_decoder_out_to_cpu() {
        with_decoder_env(Some("0"), || {
            let config = moonshine_decoder_graph_config(
                GgmlCpuGraphBackend::Gpu,
                Some(crate::device::execution_route::ExecutionProvider::Vulkan),
            );
            assert_eq!(config.backend, GgmlCpuGraphBackend::Cpu);
            assert!(!config.use_scheduler);
        });
    }

    #[test]
    fn full_device_vulkan_keeps_moonshine_decoder_on_gpu() {
        with_decoder_env(None, || {
            let config = moonshine_decoder_graph_config_with_placement(
                GgmlCpuGraphBackend::Gpu,
                Some(crate::device::execution_route::ExecutionProvider::Vulkan),
                Some(ExecutionPlacement::FullDevice),
            );
            assert_eq!(config.backend, GgmlCpuGraphBackend::Gpu);
        });
    }

    #[test]
    fn exact_cuda_and_hip_graph_configs_keep_decoder_on_gpu() {
        with_decoder_env(None, || {
            for provider in [
                crate::device::execution_route::ExecutionProvider::Cuda,
                crate::device::execution_route::ExecutionProvider::Hip,
            ] {
                let config =
                    moonshine_decoder_graph_config(GgmlCpuGraphBackend::Gpu, Some(provider));
                assert_eq!(config.backend, GgmlCpuGraphBackend::Gpu, "{provider:?}");
                assert!(!config.use_scheduler, "{provider:?} must remain FullDevice");
            }
        });
    }

    #[test]
    fn explicit_gpu_stage_override_can_force_vulkan_decoder() {
        with_decoder_env(Some("1"), || {
            let config = moonshine_decoder_graph_config(
                GgmlCpuGraphBackend::Gpu,
                Some(crate::device::execution_route::ExecutionProvider::Vulkan),
            );
            assert_eq!(config.backend, GgmlCpuGraphBackend::Gpu);
            assert!(!config.use_scheduler);
        });
    }

    #[test]
    fn non_vulkan_full_device_backends_ignore_cpu_stage_override() {
        with_decoder_env(Some("0"), || {
            assert_eq!(
                moonshine_decoder_graph_config(
                    GgmlCpuGraphBackend::Gpu,
                    Some(crate::device::execution_route::ExecutionProvider::Cuda),
                )
                .backend,
                GgmlCpuGraphBackend::Gpu
            );
            assert!(decoder_gpu_enabled_with_inputs(
                GgmlCpuGraphBackend::Metal,
                Some("0"),
                None,
            ));
        });
    }

    #[test]
    fn request_budgets_share_the_same_decoder_config_and_identity() {
        crate::test_process_env::with_test_process_env(
            [(GgmlCpuGraphConfig::THREADS_ENV, Some("8".into()))],
            || {
                let baseline = moonshine_decoder_graph_config(GgmlCpuGraphBackend::Cpu, None);
                assert_eq!(baseline.n_threads, Some(8));
                for budget in [Some(2), Some(3), None] {
                    let _request_threads = install_request_inference_threads_override(budget);
                    let config = moonshine_decoder_graph_config(GgmlCpuGraphBackend::Cpu, None);
                    assert_eq!(config, baseline);
                    assert_eq!(
                        moonshine_graph_config_identity(config),
                        moonshine_graph_config_identity(baseline)
                    );
                }
            },
        );
    }
}
