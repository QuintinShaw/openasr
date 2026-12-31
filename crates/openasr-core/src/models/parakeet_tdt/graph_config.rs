use crate::device::execution_route::ExecutionProvider;
use crate::ggml_runtime::ffi::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};

pub(super) fn supports_cpu_graph(index: &crate::GgufTensorIndex) -> bool {
    index.tensors().iter().all(|tensor| {
        matches!(
            tensor.ggml_type,
            GGML_TYPE_F32 | GGML_TYPE_F16 | GGML_TYPE_Q8_0
        )
    })
}

pub(super) fn has_q8_encoder(index: &crate::GgufTensorIndex) -> bool {
    index
        .tensors()
        .iter()
        .any(|tensor| tensor.ggml_type == GGML_TYPE_Q8_0 && tensor.name.starts_with("enc."))
}

pub(crate) fn parakeet_tdt_encoder_graph_config(
    backend: GgmlCpuGraphBackend,
) -> GgmlCpuGraphConfig {
    let mut config = crate::models::fastconformer::parakeet::encoder_graph_config(backend);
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
    pub(super) fn for_request(
        config: GgmlCpuGraphConfig,
        q8_encoder: bool,
    ) -> Result<Self, String> {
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
                resident: parakeet_tdt_resident_predictor_state(config, q8_encoder),
                trace,
            })
        }
    }
}

fn parakeet_tdt_resident_predictor_state(config: GgmlCpuGraphConfig, q8_encoder: bool) -> bool {
    let preference = crate::ggml_runtime::request_backend_override();
    parakeet_tdt_resident_predictor_state_with_inputs(
        config,
        preference.as_ref(),
        crate::models::native_execution_services::current_execution_placement(),
        q8_encoder,
    )
}

fn parakeet_tdt_resident_predictor_state_with_inputs(
    config: GgmlCpuGraphConfig,
    preference: Option<&crate::ggml_runtime::RequestBackendPreference>,
    placement: Option<crate::device::execution_policy::ExecutionPlacement>,
    q8_encoder: bool,
) -> bool {
    // A direct Metal predictor shares its submission with the next joint.
    // The standalone joint reads the resident projection after a blank.
    if config.backend == GgmlCpuGraphBackend::Metal && !config.use_scheduler {
        return true;
    }
    // CUDA's combined submission helped Q8 encoder kernels, but not
    // consistently FP16. Use the admitted tensor layout, not a pack label.
    matches!(
        (config.backend, config.use_scheduler, preference, placement),
        (
            GgmlCpuGraphBackend::Gpu,
            false,
            Some(crate::ggml_runtime::RequestBackendPreference::Exact(route)),
            Some(crate::device::execution_policy::ExecutionPlacement::FullDevice),
        ) if route.provider == ExecutionProvider::Vulkan
            || (route.provider == ExecutionProvider::Cuda && q8_encoder)
    )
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
        let plan = |backend| {
            TdtHeadPlan::for_request(parakeet_tdt_encoder_graph_config(backend), false).unwrap()
        };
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
        assert!(TdtHeadPlan::for_request(parakeet_tdt_encoder_graph_config(gpu), true).is_ok());
        receipt.enable_full_graph_trace();
        let config = parakeet_tdt_encoder_graph_config(gpu);
        assert!(config.use_scheduler);
        assert!(TdtHeadPlan::for_request(config, true).is_err());
    }

    #[test]
    fn encoder_preserves_the_resolved_metal_backend() {
        assert_eq!(
            parakeet_tdt_encoder_graph_config(GgmlCpuGraphBackend::Metal).backend,
            GgmlCpuGraphBackend::Metal
        );
    }

    #[test]
    fn discrete_resident_predictor_state_requires_direct_cuda_or_vulkan() {
        let mut direct_gpu =
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Gpu);
        direct_gpu.use_scheduler = false;
        let vulkan = exact_preference(ExecutionProvider::Vulkan);
        assert!(parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&vulkan),
            Some(ExecutionPlacement::FullDevice),
            false,
        ));
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&exact_preference(ExecutionProvider::Hip)),
            Some(ExecutionPlacement::FullDevice),
            true,
        ));
        let cuda = exact_preference(ExecutionProvider::Cuda);
        assert!(parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&cuda),
            Some(ExecutionPlacement::FullDevice),
            true,
        ));
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&cuda),
            Some(ExecutionPlacement::FullDevice),
            false,
        ));
        let mut scheduled = direct_gpu;
        scheduled.use_scheduler = true;
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            scheduled,
            Some(&cuda),
            Some(ExecutionPlacement::FullDevice),
            true,
        ));
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            direct_gpu,
            Some(&cuda),
            Some(ExecutionPlacement::Hybrid),
            true,
        ));
    }

    #[test]
    fn direct_metal_keeps_predictor_state_for_the_combined_step() {
        let mut config =
            GgmlCpuGraphConfig::runtime_default_for_resolved_backend(GgmlCpuGraphBackend::Metal);
        config.use_scheduler = false;
        assert!(matches!(
            TdtHeadPlan::for_request(config, false),
            Ok(TdtHeadPlan::Graph { resident: true, .. })
        ));
        config.use_scheduler = true;
        assert!(!parakeet_tdt_resident_predictor_state_with_inputs(
            config,
            Some(&exact_preference(ExecutionProvider::Metal)),
            Some(ExecutionPlacement::Hybrid),
            false,
        ));
    }
}
