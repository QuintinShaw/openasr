mod arena_weight_pipeline;
mod backend;
mod backend_graph_lifecycle;
pub(crate) mod backend_memory;
pub(crate) mod backend_memory_admission;
mod cpu_graph;
#[cfg(test)]
pub(crate) use cpu_graph::cancel_after_native_polls_for_test;
mod cpu_requirements;
mod decode_conformance;
mod env_flags;
mod execution_telemetry;
pub(crate) mod ffi;
mod gguf_c_parser_sandbox;
pub mod gguf_header;
mod gguf_metadata;
mod gguf_tensor_data;
mod gguf_tensor_index;
mod gguf_write;
mod graph_lifecycle;
mod job_cancel;
mod kv_element;
mod package_probe;
mod runtime_preflight;
mod runtime_source;
mod static_weights;

/// Engine-wide GGUF header safety envelope. These are format/resource limits,
/// not model-context limits; tensor payload bytes remain governed by the
/// model pack and execution-memory planner.
pub(crate) const MAX_RUNTIME_GGUF_TENSORS: u64 = 1_000_000;
pub(crate) const MAX_RUNTIME_GGUF_METADATA_ENTRIES: u64 = 100_000;
pub(crate) const MAX_RUNTIME_GGUF_STRING_BYTES: u64 = 16 * 1024 * 1024;
pub(crate) const MAX_RUNTIME_GGUF_ARRAY_ELEMENTS: u64 = 16 * 1024 * 1024;
pub(crate) const MAX_RUNTIME_GGUF_HEADER_BYTES: u64 = 256 * 1024 * 1024;

pub(crate) const fn runtime_gguf_parse_limits() -> ffi::GgufParseLimits {
    ffi::GgufParseLimits {
        max_tensors: MAX_RUNTIME_GGUF_TENSORS,
        max_kv: MAX_RUNTIME_GGUF_METADATA_ENTRIES,
        max_string_bytes: MAX_RUNTIME_GGUF_STRING_BYTES,
        max_array_elements: MAX_RUNTIME_GGUF_ARRAY_ELEMENTS,
        max_header_bytes: MAX_RUNTIME_GGUF_HEADER_BYTES,
    }
}

pub(crate) use crate::StrongFileIdentity;
pub(crate) use arena_weight_pipeline::{
    ArenaAllocError, WeightSlot, alloc_static_f16, alloc_static_f32, bind_loaded,
    upload_static_f16, upload_static_f32,
};
#[cfg(any(windows, test))]
pub(crate) use backend::lock_verified_backend_load_files;
pub use backend::{
    BackendPluginActivationError, GgmlBackend, GgmlBackendDevice, GgmlBackendKind, GgmlCpuFeatures,
    GgmlDeviceMemory, GgmlRuntimeError, GgmlRuntimeInfo, OPTIONAL_BACKEND_PACK_ENV,
    backend_plugin_activation_status, backend_plugin_host_available,
    bundled_backend_activation_status, ggml_available_devices, ggml_hip_tuning_summary,
    ggml_native_build_enabled, ggml_runtime_boot_summary, ggml_runtime_info,
};
pub(crate) use backend::{
    accelerated_device_rank, activate_attested_qualification_backend,
    activated_backend_execution_identity, activated_backend_execution_provider,
    apply_vulkan_device_local_buffer_policy, ensure_backends_loaded, ggml_backend_dl_build_enabled,
    preferred_accelerated_device, probe_backend_plugin_identity_candidate,
    probe_exact_backend_plugin_candidate,
};
pub(crate) use backend_memory::{
    BackendMemoryBytes, BackendMemoryLifecyclePoint, BackendMemoryStatsSnapshot,
    BackendMemoryUnknownReason, SafeBackendMemoryReceipt,
};
#[allow(unused_imports)]
pub(crate) use cpu_graph::GgmlLstmGateOrder;
pub(crate) use cpu_graph::provider_decode_reuse_policy;
pub use cpu_graph::{
    AutoGpuPolicy, GgmlCpuBinaryOp, GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgmlCpuGraphError,
    GgmlCpuGraphRunner, GgmlCpuGraphThreadingWorkload, GgmlDecodeLogitsConsumers,
    GgmlDecodeOutputContract, GgmlDecodeOutputPlan, GgmlDecodeReuseMode,
    GgmlRequestOutputRequirement, RequestBackendOverrideGuard, RequestBackendPreference,
    ResolvedFamilyRuntimeInput, install_request_backend_override, request_backend_override,
    resolve_request_execution_route,
};
pub(crate) use cpu_graph::{
    GgmlBackendCapabilities, GgmlComputeOutput, GgmlCpuGraphBuilder, GgmlCpuTensor,
    GgmlFlashAttentionPrecision, GgmlGraphShapeKey, GgmlLoadedTensor,
    GgmlLoadedWeightBindingIdentity, GgmlLoadedWeightContext, GgmlMatmulPrecision,
    GgmlNativeGqaCapability, GgmlPersistentGraphSession, GgmlRopeExtParams,
    GgmlSameShapePersistentGraph, GgmlStaticTensor, GgmlStaticTensorArena, LoadedWeightOwnerCache,
    ResidentDeviceCopyCapability, ResidentHostImportCapability,
    encoder_same_shape_reuse_is_enabled, exact_discrete_gpu_unified_owner_is_proven,
    proven_discrete_gpu_provider,
};
pub use decode_conformance::{
    DecodeFirstDivergenceClass, DiagnosticDecodeConformanceSuite, DiagnosticDecodeSelection,
    DiagnosticDecoderGraphMode, DiagnosticFamilyCompactPolicy, DiagnosticFourQuadrantReport,
    DiagnosticLayer1Case, DiagnosticLayer1Report, DiagnosticLayer2Report, DiagnosticQuadrantTrace,
    EncoderDecoderSplitLane, EncoderDecoderSplitProbeRecord, EncoderKernelStageClass,
    GPU_DECODE_CONFORMANCE_PRODUCTION_VOCAB, GPU_DECODE_CONFORMANCE_SCHEMA,
    SHORT_AUDIO_RECEIPT_MAX_DECODE_STEPS, ShortAudioReceiptDecodeDiagnostics,
    ShortAudioReceiptDecodeStep, ShortAudioReceiptOutputPlan, ShortAudioReceiptReuseMode,
    run_diagnostic_decode_conformance_suite, run_diagnostic_four_quadrant_exact_route_probe,
    run_diagnostic_layer1_exact_route_probe, run_diagnostic_layer2_exact_route_probe,
};
#[allow(unused_imports)]
pub(crate) use decode_conformance::{
    DiagnosticFourQuadrantClassificationInput, EncoderKernelStageChecksumPair,
    EncoderKernelStageClassification, EncoderKernelStageClassificationInput,
    EncoderKernelStageLayerChecksums, EncoderKernelStageStemChecksums,
    classify_encoder_kernel_stage, classify_four_quadrant_first_divergence,
    diagnostic_host_first_max_token, diagnostic_logits_sha256, diagnostic_top2,
    run_diagnostic_dual_output_conformance, run_diagnostic_four_quadrant_cpu_probe,
    synthetic_cpu_encoder_decoder_split_record,
};
pub(crate) use env_flags::{env_toggle_with_raw, env_var_truthy};
pub use execution_telemetry::{
    GgmlExecutionNodeSample, GgmlExecutionPlacementSummary, GgmlExecutionTelemetryCollector,
    GgmlExecutionTelemetryGuard,
};
pub(crate) use execution_telemetry::{
    current_execution_telemetry_collector, install_execution_telemetry_collector,
};
#[cfg(test)]
pub(crate) use ffi::{GGML_TYPE_COUNT, GGML_TYPE_F8_E4M3, GGML_TYPE_Q2_0, checked_ggml_type};
pub(crate) use ffi::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, ggml_is_quantized_checked,
};
pub(crate) use gguf_c_parser_sandbox::load_gguf_metadata_and_tensor_index_with_c_parser_sandbox;
pub use gguf_c_parser_sandbox::{
    GGUF_C_PARSER_SANDBOX_HELPER_ARG, GgufCParserSandboxError,
    render_gguf_c_parser_sandbox_child_output,
};
#[cfg(test)]
pub(crate) use gguf_metadata::bounded_parse_call_count_for_current_thread;
pub use gguf_metadata::{
    GgufMetadata, GgufMetadataReadError, GgufMetadataValue, read_gguf_metadata,
    read_gguf_metadata_from_runtime_source,
};
pub(crate) use gguf_metadata::{
    bounded_gguf_parser_payload_wire_multiplier, bounded_gguf_parser_structural_bytes,
    read_gguf_metadata_from_runtime_source_with_limits,
};
pub use gguf_tensor_data::{
    GgufHostTensorPayload, GgufOwnedWeightTensorPayload, GgufTensorDataReadError,
    GgufTensorDataReader, GgufWeightTensorElementType, GgufWeightTensorPayload,
};
// The stack-view consumer is currently behind an incomplete-family sentinel.
#[allow(unused_imports)]
pub(crate) use gguf_tensor_data::GgufWeightTensorView;
pub(crate) use gguf_tensor_data::{
    HostF16Bits, HostTensorBytes, dequantize_ggml_row_to_f32, ggml_row_size_bytes,
};
#[cfg(test)]
pub(crate) use gguf_tensor_index::GgufTensorIndexSnapshot;
pub(crate) use gguf_tensor_index::read_gguf_tensor_index_from_runtime_source_with_limits;
pub use gguf_tensor_index::{
    GgufTensorAccessRecord, GgufTensorIndex, GgufTensorIndexReadError, GgufTensorMetadata,
    read_gguf_tensor_index, read_gguf_tensor_index_from_runtime_source,
};
pub use gguf_write::{BUILD_COMMIT_ENV, OASR_METADATA_KEY_BUILD_COMMIT};
pub(crate) use gguf_write::{
    GgufStreamTensorSpec, GgufWriteError, GgufWriteTensor, GgufWriteTensorType, GgufWriteValue,
    build_provenance_from_env, quantize_f32_to_ggml_tensor_data,
    quantize_f32_to_ggml_tensor_data_into, write_gguf_file_streaming_v0, write_gguf_file_v0,
};
#[cfg(test)]
pub(crate) use graph_lifecycle::test_opaque_graph_id_mint_count;
pub use graph_lifecycle::{
    GGML_GRAPH_LIFECYCLE_SCHEMA, GgmlActualDeviceFacts, GgmlCaptureExecutableChange,
    GgmlCaptureObservationPhase, GgmlGraphLifecycleCollector, GgmlGraphLifecycleEvent,
    GgmlGraphLifecycleEventKind, GgmlGraphLifecycleGuard, GgmlGraphLifecycleSnapshot,
    GgmlGraphPoisonReason, GgmlGraphRebuildReason, ggml_graph_lifecycle_json_shape_is_strict,
};
pub(crate) use graph_lifecycle::{
    GgmlComputeEvidenceRef, GgmlGraphLifecycleGeneration, GgmlSelectionEvidenceRef,
    current_graph_lifecycle_collector, install_graph_lifecycle_collector, mint_opaque_graph_id,
};
#[cfg(test)]
pub(crate) use job_cancel::thread_job_cancel_flag_data;
pub(crate) use job_cancel::{
    InheritedJobCancelGuard, arm_thread_job_cancel_flag, cancel_flag_requested_from_data,
    disarm_thread_job_cancel_flag_if_current, thread_job_cancel_flag, thread_job_cancel_requested,
};
pub(crate) use kv_element::GgmlKvElementType;
#[cfg(test)]
pub(crate) use kv_element::dequantize_q8_0_rows;
pub(crate) use package_probe::probe_ggml_package_file;
pub use package_probe::{
    GgmlPackageExtensionHint, GgmlPackageFormat, GgmlPackageModelIdentityProbe, GgmlPackageProbe,
    GgmlPackageProbeError, OPENASR_RUNTIME_PACK_EXTENSION, has_openasr_runtime_pack_extension,
    probe_ggml_package_model_identity, probe_ggml_package_path,
};
#[cfg(test)]
pub(crate) use runtime_preflight::load_runtime_source_metadata_and_tensor_index;
pub use runtime_preflight::{
    GgufRuntimeSourcePreflight, RuntimeSourceMetadataAndTensorIndexPreflightError,
};
pub(crate) use runtime_preflight::{
    RuntimeSourceTensorReaderError, build_runtime_tensor_reader_from_preflight,
    load_runtime_source_metadata_and_tensor_index_from_source,
};
pub use runtime_source::{
    GgmlRuntimeSource, GgmlRuntimeSourcePathError, validate_ggml_runtime_source_path,
};
pub(crate) use runtime_source::{resolve_content_id, unreadable_content_id};
pub(crate) use static_weights::{StaticWeightBuilder, StaticWeights};
