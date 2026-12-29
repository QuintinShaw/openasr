use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};
use crate::models::graph_runtime_config::{
    ModelMetalRuntimeOverrides, configure_model_runtime_graph_config_from_env,
};

const OPENASR_PARAKEET_TDT_RESIDENT_PREDICTOR_STATE: &str =
    "OPENASR_PARAKEET_TDT_RESIDENT_PREDICTOR_STATE";

pub(crate) fn parakeet_tdt_encoder_graph_config(
    backend: GgmlCpuGraphBackend,
) -> GgmlCpuGraphConfig {
    let mut config = configure_model_runtime_graph_config_from_env(
        GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend),
        ModelMetalRuntimeOverrides {
            default_use_scheduler_when_unset: None,
            default_n_threads_when_unset: None,
        },
    );
    // A trace binds each compute to a single prepared graph. Alternating
    // predictor and joint on one scheduler would reprepare them per symbol.
    if config.backend == GgmlCpuGraphBackend::Cpu
        && crate::models::native_execution_services::selection_evidence_requested()
    {
        config.use_scheduler = false;
    }
    config
}

/// The joint graph has distinct outputs for strict selection evidence.
/// Freeze that layout alongside predictor residency before cache lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum TdtHeadPlan {
    Host,
    Graph { resident: bool, trace: bool },
}

impl TdtHeadPlan {
    pub(super) fn for_request(config: GgmlCpuGraphConfig) -> Result<Self, String> {
        let trace = crate::models::native_execution_services::selection_evidence_requested();
        if trace && config.use_scheduler {
            return Err(
                "parakeet-tdt selection traces require direct CPU or full-device execution"
                    .to_string(),
            );
        }
        if config.backend == GgmlCpuGraphBackend::Cpu && !trace {
            Ok(Self::Host)
        } else {
            Ok(Self::Graph {
                resident: parakeet_tdt_resident_predictor_state(config),
                trace,
            })
        }
    }
}

pub(crate) fn parakeet_tdt_resident_predictor_state(config: GgmlCpuGraphConfig) -> bool {
    let raw = std::env::var(OPENASR_PARAKEET_TDT_RESIDENT_PREDICTOR_STATE).ok();
    let preference = crate::ggml_runtime::request_backend_override();
    parakeet_tdt_resident_predictor_state_with_inputs(
        config,
        preference.as_ref(),
        crate::models::native_execution_services::current_execution_placement(),
        raw.as_deref(),
    )
}

fn parakeet_tdt_resident_predictor_state_with_inputs(
    config: GgmlCpuGraphConfig,
    preference: Option<&crate::ggml_runtime::RequestBackendPreference>,
    placement: Option<crate::device::execution_policy::ExecutionPlacement>,
    raw: Option<&str>,
) -> bool {
    // A direct Metal predictor shares its submission with the next joint.
    // The standalone joint reads the resident projection after a blank.
    if config.backend == GgmlCpuGraphBackend::Metal && !config.use_scheduler {
        return true;
    }
    // CUDA's small host transfers are cheaper than the extra recurrent-state
    // CPY nodes on RTX 3060 (five-run q8 median regressed by 0.69%). Vulkan's
    // corresponding median improved by 3.72%, so keep the shared mechanism but
    // qualify only the provider with a measured Pareto win.
    let validated_discrete_gpu = matches!(
        (config.backend, config.use_scheduler, preference, placement),
        (
            GgmlCpuGraphBackend::Gpu,
            false,
            Some(crate::ggml_runtime::RequestBackendPreference::Exact(route)),
            Some(crate::device::execution_policy::ExecutionPlacement::FullDevice),
        ) if route.provider == crate::device::execution_route::ExecutionProvider::Vulkan
    );
    validated_discrete_gpu && crate::ggml_runtime::env_toggle_with_raw(None, raw, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::execution_policy::ExecutionPlacement;
    use crate::device::execution_route::{
        DeviceAddressability, ExecutionProvider, ResolvedExecutionRoute, RouteDeviceKind,
    };
    use crate::ggml_runtime::RequestBackendPreference;

    fn exact_preference(provider: ExecutionProvider) -> RequestBackendPreference {
        RequestBackendPreference::Exact(ResolvedExecutionRoute {
            provider,
            stable_id: format!("{}0", provider.as_str()),
            registry_ordinal: 0,
            kind: RouteDeviceKind::Accelerated,
            addressability: DeviceAddressability::NotExactlyAddressable {
                reason: "parakeet-tdt resident predictor policy fixture",
            },
        })
    }

    #[test]
    fn a_trace_cannot_reuse_an_untraced_predictor_or_override_the_device() {
        use crate::models::native_execution_services::install_execution_receipt_collector;
        let cpu = GgmlCpuGraphBackend::Cpu;
        let metal = GgmlCpuGraphBackend::Metal;
        let plan =
            |backend| TdtHeadPlan::for_request(parakeet_tdt_encoder_graph_config(backend)).unwrap();
        let receipt = crate::NativeExecutionReceiptCollector::new();
        let scope = install_execution_receipt_collector(Some(receipt.clone()));
        assert_eq!(plan(cpu), TdtHeadPlan::Host);
        let regular = plan(metal);
        assert!(matches!(regular, TdtHeadPlan::Graph { trace: false, .. }));
        receipt.enable_full_graph_trace();
        for backend in [cpu, metal] {
            let config = parakeet_tdt_encoder_graph_config(backend);
            assert_eq!(config.backend, backend);
            assert!(!config.use_scheduler);
            assert!(matches!(
                plan(backend),
                TdtHeadPlan::Graph { trace: true, .. }
            ));
        }
        assert_ne!(plan(metal), regular);
        drop(scope);
        assert_eq!(plan(cpu), TdtHeadPlan::Host);
        assert_eq!(plan(metal), regular);
    }

    #[test]
    fn a_strict_trace_must_not_silently_switch_from_hybrid_to_direct() {
        use crate::models::native_execution_services::{
            ExecutionLaneKey, install_execution_receipt_collector, install_resolved_execution_lane,
        };
        let gpu = GgmlCpuGraphBackend::Gpu;
        let hybrid =
            ExecutionLaneKey::unscoped_for_backend(gpu).for_stage(gpu, ExecutionPlacement::Hybrid);
        let _lane = install_resolved_execution_lane(hybrid);
        let receipt = crate::NativeExecutionReceiptCollector::new();
        let _collector = install_execution_receipt_collector(Some(receipt.clone()));
        assert!(parakeet_tdt_encoder_graph_config(gpu).use_scheduler);
        assert!(TdtHeadPlan::for_request(parakeet_tdt_encoder_graph_config(gpu)).is_ok());
        receipt.enable_full_graph_trace();
        let config = parakeet_tdt_encoder_graph_config(gpu);
        assert!(config.use_scheduler);
        assert!(TdtHeadPlan::for_request(config).is_err());
    }

    #[test]
    fn encoder_preserves_the_resolved_metal_backend() {
        assert_eq!(
            parakeet_tdt_encoder_graph_config(GgmlCpuGraphBackend::Metal).backend,
            GgmlCpuGraphBackend::Metal
        );
    }

    #[test]
    fn discrete_resident_predictor_state_is_exact_vulkan_direct_only() {
        let mut direct_gpu =
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Gpu);
        direct_gpu.use_scheduler = false;
        let vulkan = exact_preference(ExecutionProvider::Vulkan);
        assert!(parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&vulkan),
            Some(ExecutionPlacement::FullDevice),
            None,
        ));
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&vulkan),
            Some(ExecutionPlacement::FullDevice),
            Some("0"),
        ));

        for provider in [ExecutionProvider::Cuda, ExecutionProvider::Hip] {
            let preference = exact_preference(provider);
            assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
                direct_gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                None,
            ));
        }
        let cuda = exact_preference(ExecutionProvider::Cuda);
        let mut scheduled = direct_gpu;
        scheduled.use_scheduler = true;
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            scheduled,
            Some(&cuda),
            Some(ExecutionPlacement::FullDevice),
            None,
        ));
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&cuda),
            Some(ExecutionPlacement::Hybrid),
            None,
        ));
    }

    #[test]
    fn direct_metal_keeps_predictor_state_for_the_combined_step() {
        let mut config =
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Metal);
        config.use_scheduler = false;
        assert!(matches!(
            TdtHeadPlan::for_request(config),
            Ok(TdtHeadPlan::Graph { resident: true, .. })
        ));
        config.use_scheduler = true;
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            config,
            Some(&exact_preference(ExecutionProvider::Metal)),
            Some(ExecutionPlacement::Hybrid),
            None,
        ));
    }
}
