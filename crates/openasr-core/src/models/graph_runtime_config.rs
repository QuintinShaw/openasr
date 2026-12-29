use std::cell::Cell;

use crate::device::execution_policy::ExecutionPlacement;
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};

use super::ggml_graph_config::configure_model_graph_config;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ModelMetalRuntimeOverrides {
    pub default_use_scheduler_when_unset: Option<bool>,
    pub default_n_threads_when_unset: Option<usize>,
}

thread_local! {
    static REQUEST_INFERENCE_THREADS: Cell<Option<usize>> = const { Cell::new(None) };
}

pub(crate) struct RequestInferenceThreadsOverrideGuard {
    previous: Option<usize>,
}

impl Drop for RequestInferenceThreadsOverrideGuard {
    fn drop(&mut self) {
        REQUEST_INFERENCE_THREADS.with(|threads| threads.set(self.previous));
    }
}

pub(crate) fn install_request_inference_threads_override(
    inference_threads: Option<usize>,
) -> RequestInferenceThreadsOverrideGuard {
    let previous = REQUEST_INFERENCE_THREADS.with(|threads| {
        let previous = threads.get();
        threads.set(inference_threads);
        previous
    });
    RequestInferenceThreadsOverrideGuard { previous }
}

pub(crate) fn request_inference_threads_override() -> Option<usize> {
    REQUEST_INFERENCE_THREADS.with(Cell::get)
}

// Graph configs describe the reusable runner's baseline. Request budgets are
// applied at compute time, never baked into a stage default or cache key.
pub(crate) fn has_explicit_thread_override() -> bool {
    std::env::var_os(GgmlCpuGraphConfig::THREADS_ENV).is_some()
}

pub(crate) fn linux_x86_openmp() -> bool {
    cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64",
        feature = "openmp"
    )) && matches!(option_env!("OPENASR_GGML_OPENMP"), None | Some("1"))
}

fn default_cpu_owners_enabled() -> bool {
    linux_x86_openmp()
        && !has_explicit_thread_override()
        && std::env::var_os(GgmlCpuGraphConfig::USE_SCHEDULER_ENV).is_none()
}

/// Only the offline single-sequence route has been qualified. In particular,
/// reusing a graph must not also opt a CPU request into serve-batch.
pub(crate) fn serial_seq2seq_runtime(
    runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput,
    family: &str,
    model: Option<&str>,
    options: &super::ggml_asr_executor::GgmlAsrExecutionOptions,
    types: impl Iterator<Item = i32>,
) -> crate::ggml_runtime::ResolvedFamilyRuntimeInput {
    use crate::ggml_runtime::{GGML_TYPE_F32, GGML_TYPE_Q8_0};
    if runtime.backend() != GgmlCpuGraphBackend::Cpu
        || family != crate::arch::MOONSHINE_GGML_ADAPTER_ID
        || model != Some("moonshine-tiny")
        || !default_cpu_owners_enabled()
        || options.serve_batch.enabled()
        || crate::adapter_pack::active_adapter_path(options.adapter_path.as_deref()).is_some()
    {
        return runtime;
    }
    // Moonshine derives words after decode. Its unquantized importer writes
    // F32 matrices; qualify the actual storage rather than the pack label.
    let mut types = types.peekable();
    if types.peek().is_some() && types.all(|ty| matches!(ty, GGML_TYPE_F32 | GGML_TYPE_Q8_0)) {
        runtime.for_serial_cpu_seq2seq()
    } else {
        runtime
    }
}

/// libgomp counts parked workers from other owner threads when deciding
/// whether to shorten barrier spins. Sequential CPU stages can instead
/// resize a single team without changing either stage's compute budget.
/// Keep the owner choice stable across requests with different thread caps.
pub(crate) fn prefer_shared_cpu_owner(
    backend: GgmlCpuGraphBackend,
    encoder: GgmlCpuGraphConfig,
    decoder: GgmlCpuGraphConfig,
    reuse: crate::ggml_runtime::GgmlDecodeReuseMode,
) -> bool {
    default_cpu_owners_enabled()
        && backend == GgmlCpuGraphBackend::Cpu
        && encoder.backend == backend
        && decoder.backend == backend
        // Only direct CPU decoders qualified for shared-owner persistence.
        && (reuse == crate::ggml_runtime::GgmlDecodeReuseMode::FreshGraph || !decoder.use_scheduler)
}

/// Make the policy candidate's placement an executable request contract.
/// Family defaults and operator scheduler knobs are resolved first; an active
/// candidate then wins because fallback must attempt a materially distinct
/// placement rather than relabel the same graph configuration.
pub(crate) fn apply_request_execution_placement(config: GgmlCpuGraphConfig) -> GgmlCpuGraphConfig {
    let Some(placement) = crate::models::native_execution_services::current_execution_placement()
    else {
        return config;
    };
    apply_execution_placement(config, placement)
}

pub(crate) fn apply_execution_placement(
    mut config: GgmlCpuGraphConfig,
    placement: ExecutionPlacement,
) -> GgmlCpuGraphConfig {
    match placement {
        ExecutionPlacement::CpuOnly => {
            config.backend = GgmlCpuGraphBackend::Cpu;
            // A scheduler is not synonymous with a CPU/device hybrid. With a
            // CPU backend the scheduler's optional helpers are CPU-class
            // accelerators (for example BLAS), so preserving the family's
            // validated scheduler choice still satisfies CpuOnly. Disabling
            // it here silently selected different kernels and changed model
            // numerics for the same explicit CPU request.
        }
        ExecutionPlacement::FullDevice => {
            // ggml's multi-backend scheduler requires a CPU backend as its
            // final fallback participant. That is incompatible with the
            // FullDevice contract even when every currently known op happens
            // to offload: a later unsupported op could legally execute on the
            // CPU before the post-compute telemetry gate observes it. Use the
            // selected accelerator directly instead.
            if config.backend.is_gpu_class() {
                config.use_scheduler = false;
            }
        }
        ExecutionPlacement::Hybrid => {
            // The ggml multi-backend scheduler is the implemented CPU/device
            // split path. CPU-only stages remain direct CPU stages.
            if config.backend.is_gpu_class() {
                config.use_scheduler = true;
            }
        }
    }
    config
}

pub(crate) fn configure_model_runtime_graph_config(
    base: GgmlCpuGraphConfig,
    has_explicit_scheduler_override: bool,
    has_explicit_thread_override: bool,
    metal_overrides: ModelMetalRuntimeOverrides,
) -> GgmlCpuGraphConfig {
    let mut config = configure_model_graph_config(base, has_explicit_scheduler_override);
    if matches!(config.backend, GgmlCpuGraphBackend::Metal) {
        if !has_explicit_scheduler_override
            && let Some(default_use_scheduler) = metal_overrides.default_use_scheduler_when_unset
        {
            config.use_scheduler = default_use_scheduler;
        }
        if !has_explicit_thread_override
            && let Some(default_n_threads) = metal_overrides.default_n_threads_when_unset
        {
            config.n_threads = Some(default_n_threads);
        }
    }
    apply_request_execution_placement(config)
}

pub(crate) fn configure_model_runtime_graph_config_from_env(
    base: GgmlCpuGraphConfig,
    metal_overrides: ModelMetalRuntimeOverrides,
) -> GgmlCpuGraphConfig {
    configure_model_runtime_graph_config(
        base,
        std::env::var_os(GgmlCpuGraphConfig::USE_SCHEDULER_ENV).is_some(),
        has_explicit_thread_override(),
        metal_overrides,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_cpu_seq2seq_requires_a_qualified_layout_and_request() {
        use crate::arch::{MOONSHINE_GGML_ADAPTER_ID as MOON, WHISPER_GGML_ADAPTER_ID as WHISPER};
        use crate::ggml_runtime::{
            AutoGpuPolicy, GGML_TYPE_F16 as F16, GGML_TYPE_F32 as F32, GGML_TYPE_Q4_K as Q4,
            GGML_TYPE_Q8_0 as Q8, RequestBackendPreference, ResolvedFamilyRuntimeInput,
        };
        use crate::models::ggml_asr_executor::GgmlAsrExecutionOptions;
        let cpu = ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::CpuOnly),
            AutoGpuPolicy::AllBackends,
        );
        let gpu = ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::Accelerated),
            AutoGpuPolicy::AllBackends,
        );
        let mut opts = GgmlAsrExecutionOptions::from_transcription_request(None, None, None);
        let resolve = |runtime, family, id, options: &GgmlAsrExecutionOptions, types: &[i32]| {
            serial_seq2seq_runtime(runtime, family, Some(id), options, types.iter().copied())
        };
        let expected = if linux_x86_openmp()
            && !has_explicit_thread_override()
            && std::env::var_os(GgmlCpuGraphConfig::USE_SCHEDULER_ENV).is_none()
        {
            cpu.for_serial_cpu_seq2seq()
        } else {
            cpu
        };
        assert_eq!(
            resolve(cpu, WHISPER, "whisper-tiny", &opts, &[F16, F32]),
            cpu
        );
        assert_eq!(resolve(gpu, MOON, "moonshine-tiny", &opts, &[F32]), gpu);
        assert_eq!(
            resolve(cpu, WHISPER, "whisper-base", &opts, &[F16, Q8]),
            cpu
        );
        assert_eq!(resolve(cpu, WHISPER, "whisper-large", &opts, &[F16]), cpu);
        assert_eq!(
            resolve(cpu, MOON, "moonshine-tiny", &opts, &[Q8, F32, Q4]),
            cpu
        );
        assert_eq!(resolve(cpu, MOON, "whisper-tiny", &opts, &[F32]), cpu);
        assert_eq!(resolve(cpu, MOON, "moonshine-base", &opts, &[F32]), cpu);
        assert_eq!(
            resolve(
                cpu,
                crate::arch::FIRERED_AED_GGML_ADAPTER_ID,
                "firered-aed-l-v2",
                &opts,
                &[F16, F32]
            ),
            cpu
        );
        opts.word_timestamps = true;
        assert_eq!(resolve(cpu, WHISPER, "whisper-base", &opts, &[F16]), cpu);
        assert_eq!(
            resolve(cpu, MOON, "moonshine-tiny", &opts, &[F32]),
            expected
        );
        assert_eq!(
            resolve(cpu, MOON, "moonshine-tiny", &opts, &[Q8, F32]),
            expected
        );
        assert_eq!(resolve(cpu, MOON, "moonshine-base", &opts, &[Q8, F32]), cpu);
        opts.serve_batch.max_native_sessions = 2;
        assert_eq!(resolve(cpu, MOON, "moonshine-tiny", &opts, &[F32]), cpu);
        opts.serve_batch.max_native_sessions = 1;
        opts.adapter_path = Some("adapter.oasr".into());
        assert_eq!(resolve(cpu, MOON, "moonshine-tiny", &opts, &[Q8, F32]), cpu);
    }

    #[test]
    fn shared_owner_requires_two_cpu_stages_and_preserves_request_budgets() {
        use crate::ggml_runtime::GgmlDecodeReuseMode::{FreshGraph, ReusableGraph};
        use GgmlCpuGraphBackend::{Cpu, Gpu};
        let cpu = GgmlCpuGraphConfig {
            backend: Cpu,
            ..Default::default()
        };
        let gpu = GgmlCpuGraphConfig {
            backend: Gpu,
            ..cpu
        };
        assert!(!prefer_shared_cpu_owner(Gpu, cpu, cpu, FreshGraph));
        assert!(!prefer_shared_cpu_owner(Cpu, cpu, gpu, FreshGraph));
        assert!(!prefer_shared_cpu_owner(Cpu, gpu, cpu, FreshGraph));
        let scheduled = GgmlCpuGraphConfig {
            use_scheduler: true,
            ..cpu
        };
        assert!(!prefer_shared_cpu_owner(Cpu, cpu, scheduled, ReusableGraph));
        assert_eq!(
            prefer_shared_cpu_owner(Cpu, cpu, cpu, ReusableGraph),
            prefer_shared_cpu_owner(Cpu, cpu, cpu, FreshGraph)
        );
        for cap in [None, Some(2), Some(8)] {
            let _guard = install_request_inference_threads_override(cap);
            assert_eq!(
                prefer_shared_cpu_owner(Cpu, cpu, cpu, FreshGraph),
                linux_x86_openmp()
                    && !has_explicit_thread_override()
                    && std::env::var_os(GgmlCpuGraphConfig::USE_SCHEDULER_ENV).is_none()
            );
            assert_eq!(request_inference_threads_override(), cap);
        }
    }

    #[test]
    fn applies_metal_scheduler_override_when_scheduler_env_is_unset() {
        let config = configure_model_runtime_graph_config(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                use_scheduler: false,
                ..GgmlCpuGraphConfig::conservative_default()
            },
            false,
            false,
            ModelMetalRuntimeOverrides {
                default_use_scheduler_when_unset: Some(true),
                default_n_threads_when_unset: None,
            },
        );
        assert!(config.use_scheduler);
    }

    #[test]
    fn keeps_explicit_scheduler_override_on_metal() {
        let config = configure_model_runtime_graph_config(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                use_scheduler: false,
                ..GgmlCpuGraphConfig::conservative_default()
            },
            true,
            false,
            ModelMetalRuntimeOverrides {
                default_use_scheduler_when_unset: Some(true),
                default_n_threads_when_unset: None,
            },
        );
        assert!(!config.use_scheduler);
    }

    #[test]
    fn applies_metal_thread_override_when_thread_env_is_unset() {
        let config = configure_model_runtime_graph_config(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                n_threads: Some(8),
                ..GgmlCpuGraphConfig::conservative_default()
            },
            false,
            false,
            ModelMetalRuntimeOverrides {
                default_use_scheduler_when_unset: None,
                default_n_threads_when_unset: Some(1),
            },
        );
        assert_eq!(config.n_threads, Some(1));
    }

    #[test]
    fn keeps_explicit_thread_override_on_metal() {
        let config = configure_model_runtime_graph_config(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                n_threads: Some(8),
                ..GgmlCpuGraphConfig::conservative_default()
            },
            false,
            true,
            ModelMetalRuntimeOverrides {
                default_use_scheduler_when_unset: None,
                default_n_threads_when_unset: Some(1),
            },
        );
        assert_eq!(config.n_threads, Some(8));
    }

    #[test]
    fn does_not_apply_metal_overrides_to_cpu_backend() {
        let config = configure_model_runtime_graph_config(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Cpu,
                n_threads: Some(8),
                use_scheduler: true,
                ..GgmlCpuGraphConfig::conservative_default()
            },
            false,
            false,
            ModelMetalRuntimeOverrides {
                default_use_scheduler_when_unset: Some(false),
                default_n_threads_when_unset: Some(1),
            },
        );
        assert_eq!(config.n_threads, Some(8));
        assert!(config.use_scheduler);
    }

    #[test]
    fn cpu_only_preserves_cpu_scheduler_and_cpu_class_accelerators() {
        let config = apply_execution_placement(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                use_scheduler: true,
                ..GgmlCpuGraphConfig::conservative_default()
            },
            ExecutionPlacement::CpuOnly,
        );

        assert_eq!(config.backend, GgmlCpuGraphBackend::Cpu);
        assert!(config.use_scheduler);
    }

    #[test]
    fn full_device_disables_the_cross_backend_scheduler() {
        let config = apply_execution_placement(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                use_scheduler: true,
                ..GgmlCpuGraphConfig::conservative_default()
            },
            ExecutionPlacement::FullDevice,
        );

        assert_eq!(config.backend, GgmlCpuGraphBackend::Metal);
        assert!(!config.use_scheduler);
    }

    #[test]
    fn hybrid_enables_the_cross_backend_scheduler() {
        let config = apply_execution_placement(
            GgmlCpuGraphConfig {
                backend: GgmlCpuGraphBackend::Metal,
                use_scheduler: false,
                ..GgmlCpuGraphConfig::conservative_default()
            },
            ExecutionPlacement::Hybrid,
        );

        assert_eq!(config.backend, GgmlCpuGraphBackend::Metal);
        assert!(config.use_scheduler);
    }

    #[test]
    fn request_thread_override_preserves_metal_runner_default() {
        let _guard = install_request_inference_threads_override(Some(3));
        crate::test_process_env::with_test_process_env(
            [(GgmlCpuGraphConfig::THREADS_ENV, None)],
            || {
                let config = configure_model_runtime_graph_config_from_env(
                    GgmlCpuGraphConfig::runtime_default_for_resolved_backend(
                        GgmlCpuGraphBackend::Metal,
                    ),
                    ModelMetalRuntimeOverrides {
                        default_use_scheduler_when_unset: None,
                        default_n_threads_when_unset: Some(1),
                    },
                );
                assert_eq!(config.n_threads, Some(1));
            },
        );
    }

    #[test]
    fn request_backend_override_forces_resolution() {
        use crate::ggml_runtime::{
            GgmlCpuGraphConfig, RequestBackendPreference, install_request_backend_override,
        };

        {
            let _guard = install_request_backend_override(Some(RequestBackendPreference::CpuOnly));
            let config = configure_model_runtime_graph_config_from_env(
                GgmlCpuGraphConfig::runtime_default(),
                ModelMetalRuntimeOverrides::default(),
            );
            assert_eq!(config.backend, GgmlCpuGraphBackend::Cpu);
        }

        #[cfg(target_os = "macos")]
        {
            let _guard =
                install_request_backend_override(Some(RequestBackendPreference::Accelerated));
            let config = configure_model_runtime_graph_config_from_env(
                GgmlCpuGraphConfig::runtime_default(),
                ModelMetalRuntimeOverrides::default(),
            );
            assert_eq!(config.backend, GgmlCpuGraphBackend::Metal);
        }
    }

    #[test]
    fn request_backend_override_guard_restores_previous() {
        use crate::ggml_runtime::{
            RequestBackendPreference, install_request_backend_override, request_backend_override,
        };

        let outer = install_request_backend_override(Some(RequestBackendPreference::CpuOnly));
        {
            let _inner =
                install_request_backend_override(Some(RequestBackendPreference::Accelerated));
            assert_eq!(
                request_backend_override(),
                Some(RequestBackendPreference::Accelerated)
            );
        }
        assert_eq!(
            request_backend_override(),
            Some(RequestBackendPreference::CpuOnly)
        );
        drop(outer);
        assert_eq!(request_backend_override(), None);
    }
}
