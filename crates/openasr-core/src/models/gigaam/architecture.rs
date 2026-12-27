//! Both v4 checkpoints share a family; the verified pack selects the decoder.
use super::package_import::{META_E2E_BLANK, META_E2E_CLASSES, META_RAW_BLANK, META_RAW_CLASSES};
use crate::arch::{
    GIGAAM_AUDIO_FRONTEND_ID, GIGAAM_DECODE_POLICY_ID, GIGAAM_EXECUTOR_COMPONENT_ID,
    GIGAAM_GGML_ADAPTER_ID, GIGAAM_GGML_ARCHITECTURE_ID, GIGAAM_RUNTIME_TENSOR_CONTRACT_ID,
    GIGAAM_TOKENIZER_ID, OpenAsrArchitectureDescriptor, OpenAsrBlockStackStrategy,
    OpenAsrConformanceContract, OpenAsrDecodeDriverStrategy, OpenAsrDecoderStateTopology,
    OpenAsrDialectCapability, OpenAsrEncoderAttentionSpan, OpenAsrExecutionContract,
    OpenAsrIdentityContract, OpenAsrInvocationSpan, OpenAsrLongformSliceShape,
    OpenAsrOptimizationContract, OpenAsrPackContract, OpenAsrPackImportSurface,
    OpenAsrPhraseBiasStrategy, OpenAsrPreparedRuntimeStrategy, OpenAsrQuantizationContract,
    OpenAsrTopologyContract, OpenAsrWordTimestampStrategy, SpeakerSegmentationSource,
    StreamingPartialGranularity, WordTimestampSource, core_pack_import, runtime_footprint,
};
use crate::ggml_runtime::AutoGpuPolicy;
use crate::models::ggml_family_adapter::{
    GgmlAdapterBindingStrategy, GgmlExecutionCapability, LanguageFamilyHint,
};

pub(crate) const fn architecture_descriptor() -> OpenAsrArchitectureDescriptor {
    OpenAsrArchitectureDescriptor {
        resident_footprint: runtime_footprint::GIGAAM_RESIDENT_FOOTPRINT,
        identity: OpenAsrIdentityContract {
            runtime_architecture_aliases: &["gigaam"],
            model_family: "gigaam",
            model_architecture: GIGAAM_GGML_ARCHITECTURE_ID,
            adapter_id: GIGAAM_GGML_ADAPTER_ID,
            catalog_family_id: "gigaam",
            module_slug: "gigaam",
            recognized_languages: &["en", "ru"],
            language_family_hint: LanguageFamilyHint::FixedMultilingual {
                languages: &["en", "ru"],
            },
            dialect_capability: OpenAsrDialectCapability::NotAdvertised,
        },
        pack_contract: OpenAsrPackContract {
            audio_frontend_id: GIGAAM_AUDIO_FRONTEND_ID,
            runtime_tensor_contract_id: GIGAAM_RUNTIME_TENSOR_CONTRACT_ID,
            tokenizer_id: GIGAAM_TOKENIZER_ID,
            pack_import: core_pack_import!(gigaam::convert_local_gigaam_source_to_runtime_pack),
            hparam_schema: &[
                META_RAW_CLASSES,
                META_RAW_BLANK,
                META_E2E_CLASSES,
                META_E2E_BLANK,
            ],
            runtime_validator: super::runtime_contract::validate_runtime_pack_contract,
        },
        execution_contract: OpenAsrExecutionContract {
            executor_component_id: GIGAAM_EXECUTOR_COMPONENT_ID,
            runtime_factory:
                crate::models::executor_component_registry::materialize_builtin_executor::<
                    super::executor::GigaamGgmlExecutor,
                >,
            execution_capability: GgmlExecutionCapability::DedicatedRuntimeExecutorV1,
            execution_capabilities: crate::arch::CPU_AND_FULL_DEVICE_EXECUTION,
            phrase_bias: OpenAsrPhraseBiasStrategy::Unsupported,
            supports_translation_task: false,
            supports_source_language_hint: false,
            adapter_binding: GgmlAdapterBindingStrategy::Unsupported,
            prepared_runtime: OpenAsrPreparedRuntimeStrategy::FamilyOwned,
            word_timestamps: OpenAsrWordTimestampStrategy::DecodeInvariant,
            streaming_partial_granularity: StreamingPartialGranularity::FrameSyncAppend,
            speaker_segmentation: SpeakerSegmentationSource::External,
            word_timestamp_source: WordTimestampSource::NativeEmission,
            default_file_policy: Some(super::longform::DEFAULT_FILE_POLICY),
            longform_slice_shape: OpenAsrLongformSliceShape::SharedWindow,
            invocation_span: OpenAsrInvocationSpan::Elastic,
            emits_punctuation: Some(true),
        },
        topology_contract: OpenAsrTopologyContract {
            decoder_state_topology: OpenAsrDecoderStateTopology::None,
            decode_driver: OpenAsrDecodeDriverStrategy::Dedicated {
                decode_policy_id: GIGAAM_DECODE_POLICY_ID,
                reason: "The verified variant selects CTC collapse or RNN-T predictor transitions for the selected head.",
            },
            block_stack: OpenAsrBlockStackStrategy::ArchitectureGraph {
                reason: "Zapformer uses tied bidirectional stack projections and per-layer streaming attention and convolution caches.",
            },
        },
        optimization_contract: OpenAsrOptimizationContract {
            prefer_cpu_decoder_for_multichunk_metal: false,
            auto_gpu_policy: AutoGpuPolicy::Never,
            encoder_attention_span: OpenAsrEncoderAttentionSpan::LocalChunked,
        },
        quantization_contract: OpenAsrQuantizationContract {
            tensor_classification: super::quantization::TENSOR_QUANTIZATION_CONTRACT,
        },
        conformance_contract: OpenAsrConformanceContract {
            profile_id: "gigaam",
            reference_dumper_source: None,
            skeleton_exemption: Some(
                "Both v4 variants require exact checkpoint geometry and pinned dual tokenizers; tiny synthetic packs cannot satisfy the contract. Header tests cover both layouts and local import tests exercise PackVerifier.",
            ),
            skeleton_fixture: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::device::execution_policy::ExecutionPlacement;
    use crate::device::execution_route::ExecutionProvider;

    #[test]
    fn gigaam_only_advertises_direct_accelerated_placement() {
        let capabilities = super::architecture_descriptor()
            .execution_contract
            .execution_capabilities;
        assert!(capabilities.supports_cpu());
        for provider in [
            ExecutionProvider::Metal,
            ExecutionProvider::Cuda,
            ExecutionProvider::Hip,
            ExecutionProvider::Vulkan,
        ] {
            assert!(capabilities.supports(provider, ExecutionPlacement::FullDevice));
            assert!(!capabilities.supports(provider, ExecutionPlacement::Hybrid));
        }
    }
}
