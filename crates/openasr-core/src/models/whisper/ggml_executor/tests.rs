use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use super::*;
use crate::arch::builtin_adapter_descriptor;
use crate::models::whisper::ggml_tensor_binding::WhisperGgufTensorSlot;
use crate::models::whisper::tokenizer::{
    TOKENIZER_GGML_EOT_TOKEN_ID_KEY, TOKENIZER_GGML_MERGES_KEY, TOKENIZER_GGML_MODEL_KEY,
    TOKENIZER_GGML_MODEL_VALUE_GPT2, TOKENIZER_GGML_NO_TIMESTAMPS_TOKEN_ID_KEY,
    TOKENIZER_GGML_SOT_TOKEN_ID_KEY, TOKENIZER_GGML_SPECIAL_TOKEN_IDS_KEY,
    TOKENIZER_GGML_TOKENS_KEY, TOKENIZER_GGML_TRANSCRIBE_TOKEN_ID_KEY,
};
use crate::testing::{
    TinyGgufFixtureSpec, WhisperExecutionFailureStage,
    assert_tiny_whisper_encoder_output_shape_and_finite, classify_whisper_execution_failure_stage,
    tiny_whisper_encoder_smoke_prepared_audio, tiny_whisper_encoder_smoke_real_mel_input,
    tiny_whisper_encoder_smoke_shape_for_default_fixture, write_tiny_gguf_runtime_source,
};
use crate::{
    GgufMetadata, GgufMetadataValue, read_gguf_metadata_from_runtime_source,
    validate_ggml_runtime_source_path,
};
use sha2::{Digest, Sha256};

#[test]
fn incremental_threads_only_narrow_measured_cpu_budgets() {
    use WhisperLoadedF16WeightMode::{ArenaCopy, LoadedView};
    let cpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Cpu,
        n_threads: Some(4),
        use_scheduler: true,
        ..Default::default()
    };
    for shape in [(4, 384), (6, 512)] {
        // A shared owner keeps the decoder's baseline or explicit request
        // even for the geometries that narrow the split scheduler team.
        let direct = GgmlCpuGraphConfig {
            use_scheduler: false,
            ..cpu
        };
        assert!(small_float_cpu_decoder(direct, LoadedView, shape));
        for request in [None, Some(8)] {
            assert_eq!(
                whisper_incremental_threads(direct, LoadedView, shape, request, false),
                None
            );
        }
        let budget = |request| whisper_incremental_threads(cpu, LoadedView, shape, request, false);
        assert_eq!(budget(None), (shape == (6, 512)).then_some(3));
        assert_eq!(budget(Some(8)), Some(4));
        for n in [1, 2, 3, 4, 6, 16] {
            assert_eq!(budget(Some(n)), None);
        }
    }
    let policy = |config, weights, shape, forced| {
        whisper_incremental_threads(config, weights, shape, Some(8), forced)
    };
    assert_eq!(policy(cpu, LoadedView, (4, 384), true), None);
    assert_eq!(policy(cpu, ArenaCopy, (4, 384), false), None);
    assert_eq!(policy(cpu, LoadedView, (12, 768), false), None);
    for config in [
        GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Gpu,
            ..cpu
        },
        GgmlCpuGraphConfig {
            use_scheduler: false,
            ..cpu
        },
        GgmlCpuGraphConfig {
            n_threads: Some(2),
            ..cpu
        },
    ] {
        assert_eq!(policy(config, LoadedView, (4, 384), false), None);
    }
}

// Original cross-platform prelude before ggml 75a4f5ab switched F16 CPU
// matmuls to F32 RHS. Different SIMD reductions can move the high-valued
// second frame by one ULP, even between two x86_64 runners.
const TINY_WHISPER_PRELUDE: [f32; 16] = [
    -2.2280273, 3.5140123, 2.1796875, 0.84375, -0.4921875, -1.828125, -3.1640625, 3.5039063,
    96.818474, 91.91941, 87.02035, 82.12128, 77.22221, 80.32706, 83.43189, 78.53283,
];
// The decoder-step logit digest is captured on macOS (Apple Silicon).
#[cfg(target_os = "macos")]
const GOLDEN_DIFF_TINY_WHISPER_DECODER_STEP_LOGITS_SHA256: &str =
    "4f72a3e20dd0da2292427f9dd81610e22a55df2705fc625360592ef76610a6f8";

fn exactly_addressable_preference(provider: ExecutionProvider) -> RequestBackendPreference {
    RequestBackendPreference::Exact(crate::device::execution_route::ResolvedExecutionRoute {
        provider,
        stable_id: format!("{}0", provider.as_str()),
        registry_ordinal: 0,
        kind: crate::device::execution_route::RouteDeviceKind::Accelerated,
        addressability: crate::device::execution_route::DeviceAddressability::ExactlyAddressable {
            physical_key: crate::device::execution_route::PhysicalResourceKey::new("0000:01:00.0")
                .expect("physical key"),
        },
    })
}

#[test]
fn unified_offline_path_checkouts_combined_owner_instead_of_encoder_only_actor() {
    assert!(
        whisper_should_checkout_unified_owner(false, false, true),
        "offline unified GPU must skip the encoder-only actor so prelude cannot install a second TLS backend"
    );
    assert!(!whisper_should_checkout_unified_owner(true, false, true));
    assert!(!whisper_should_checkout_unified_owner(false, true, true));
    assert!(!whisper_should_checkout_unified_owner(false, false, false));
}

#[test]
fn short_cuda_sessions_are_retained_only_on_the_combined_owner() {
    let gpu = GgmlCpuGraphBackend::Gpu;
    for (streaming, batched, enabled) in [
        (true, false, true),
        (false, true, true),
        (false, false, false),
    ] {
        let combined = whisper_should_checkout_unified_owner(streaming, batched, enabled);
        assert!(!whisper_retain_sessions(true, gpu, false, combined));
        assert!(whisper_retain_sessions(true, gpu, true, combined));
    }
    assert!(whisper_retain_sessions(true, gpu, false, true));
    assert!(!whisper_retain_sessions(false, gpu, false, true));
    assert!(whisper_retain_sessions(
        true,
        GgmlCpuGraphBackend::Metal,
        false,
        false
    ));
}

#[test]
fn unified_gpu_owner_is_limited_to_exact_direct_cuda_hip_vulkan_full_device() {
    let direct_gpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Gpu,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::conservative_default()
    };
    let medium_geometry = WhisperUnifiedRuntimeGeometry {
        decoder_layers: 24,
        decoder_hidden_size: 1024,
        tensor_storage_bytes: Some(2 * 1024 * 1024 * 1024),
    };
    let large_geometry = WhisperUnifiedRuntimeGeometry {
        decoder_layers: 32,
        decoder_hidden_size: 1280,
        tensor_storage_bytes: Some(2 * 1024 * 1024 * 1024),
    };
    let vulkan = exactly_addressable_preference(ExecutionProvider::Vulkan);
    assert!(whisper_unified_runtime_enabled_with_override(
        GgmlCpuGraphBackend::Gpu,
        Some(&vulkan),
        Some(ExecutionPlacement::FullDevice),
        direct_gpu,
        direct_gpu,
        medium_geometry,
        false,
        None,
        None,
    ));
    let cuda = exactly_addressable_preference(ExecutionProvider::Cuda);
    let hip = exactly_addressable_preference(ExecutionProvider::Hip);
    for capture_gpu in [&cuda, &hip] {
        assert!(!whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            medium_geometry,
            false,
            None,
            None,
        ));
        assert!(whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            medium_geometry,
            true,
            None,
            None,
        ));
        assert!(whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            large_geometry,
            false,
            None,
            None,
        ));
        assert!(whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            medium_geometry,
            false,
            None,
            Some("1"),
        ));
    }
    assert!(!whisper_unified_runtime_enabled_with_override(
        GgmlCpuGraphBackend::Gpu,
        Some(&vulkan),
        Some(ExecutionPlacement::FullDevice),
        direct_gpu,
        direct_gpu,
        medium_geometry,
        false,
        Some("1"),
        None,
    ));
    for provider in [
        ExecutionProvider::Cpu,
        ExecutionProvider::Metal,
        ExecutionProvider::Accelerator,
        ExecutionProvider::Unknown,
    ] {
        let preference = exactly_addressable_preference(provider);
        assert!(!whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(&preference),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            large_geometry,
            true,
            None,
            None,
        ));
    }
    let scheduled_gpu = GgmlCpuGraphConfig {
        use_scheduler: true,
        ..direct_gpu
    };
    assert!(!whisper_unified_runtime_enabled_with_override(
        GgmlCpuGraphBackend::Gpu,
        Some(&exactly_addressable_preference(ExecutionProvider::Cuda)),
        Some(ExecutionPlacement::FullDevice),
        direct_gpu,
        scheduled_gpu,
        large_geometry,
        true,
        None,
        None,
    ));
}

#[test]
fn loaded_f16_views_require_a_matching_cpu_or_direct_metal_route_and_float_pack() {
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};
    use WhisperLoadedF16WeightMode::{ArenaCopy, LoadedView};
    let cpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Cpu,
        use_scheduler: true,
        ..GgmlCpuGraphConfig::conservative_default()
    };
    let metal = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Metal,
        use_scheduler: false,
        ..cpu
    };
    let metal_pref = exactly_addressable_preference(ExecutionProvider::Metal);
    let cpu_pref = RequestBackendPreference::CpuOnly;
    let float = [GGML_TYPE_F16, GGML_TYPE_F32];
    for (config, preference, placement) in [
        (cpu, &cpu_pref, ExecutionPlacement::CpuOnly),
        (metal, &metal_pref, ExecutionPlacement::FullDevice),
    ] {
        let mode = |pref, place, enc, dec, types: &[i32], disable| {
            whisper_loaded_f16_weight_mode(
                config.backend,
                pref,
                place,
                enc,
                dec,
                types.iter().copied(),
                disable,
            )
        };
        let pref = Some(preference);
        let place = Some(placement);
        assert_eq!(mode(pref, place, config, config, &float, None), LoadedView);
        for types in [
            &[][..],
            &[GGML_TYPE_F32],
            &[GGML_TYPE_F16, GGML_TYPE_Q8_0],
            &[GGML_TYPE_F16, -1],
        ] {
            assert_eq!(mode(pref, place, config, config, types, None), ArenaCopy);
        }
        let other = if config.backend == cpu.backend {
            metal
        } else {
            cpu
        };
        assert_eq!(mode(pref, place, other, config, &float, None), ArenaCopy);
        assert_eq!(mode(pref, place, config, other, &float, None), ArenaCopy);
        assert_eq!(mode(None, place, config, config, &float, None), ArenaCopy);
        assert_eq!(
            mode(
                pref,
                Some(ExecutionPlacement::Hybrid),
                config,
                config,
                &float,
                None
            ),
            ArenaCopy
        );
        let wrong = if config.backend == cpu.backend {
            &metal_pref
        } else {
            &cpu_pref
        };
        assert_eq!(
            mode(Some(wrong), place, config, config, &float, None),
            ArenaCopy
        );
    }
    let scheduled = GgmlCpuGraphConfig {
        use_scheduler: true,
        ..metal
    };
    for (encoder, decoder, disable) in [
        (scheduled, metal, None),
        (metal, scheduled, None),
        (metal, metal, Some("1")),
    ] {
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                metal.backend,
                Some(&metal_pref),
                Some(ExecutionPlacement::FullDevice),
                encoder,
                decoder,
                float.into_iter(),
                disable,
            ),
            ArenaCopy
        );
    }
}

#[test]
fn gpu_loaded_f16_views_require_exact_direct_cuda_hip_vulkan_full_device() {
    let direct_gpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Gpu,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::conservative_default()
    };
    for provider in [
        ExecutionProvider::Cuda,
        ExecutionProvider::Hip,
        ExecutionProvider::Vulkan,
    ] {
        let preference = exactly_addressable_preference(provider);
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                direct_gpu,
                direct_gpu,
                std::iter::empty(),
                None,
            ),
            WhisperLoadedF16WeightMode::LoadedView
        );
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                direct_gpu,
                direct_gpu,
                std::iter::empty(),
                Some("1"),
            ),
            WhisperLoadedF16WeightMode::ArenaCopy
        );
    }
    for provider in [
        ExecutionProvider::Cpu,
        ExecutionProvider::Metal,
        ExecutionProvider::Accelerator,
        ExecutionProvider::Unknown,
    ] {
        let preference = exactly_addressable_preference(provider);
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                direct_gpu,
                direct_gpu,
                std::iter::empty(),
                None,
            ),
            WhisperLoadedF16WeightMode::ArenaCopy
        );
    }
    let scheduled_gpu = GgmlCpuGraphConfig {
        use_scheduler: true,
        ..direct_gpu
    };
    assert_eq!(
        whisper_loaded_f16_weight_mode(
            GgmlCpuGraphBackend::Gpu,
            Some(&exactly_addressable_preference(ExecutionProvider::Cuda)),
            Some(ExecutionPlacement::FullDevice),
            scheduled_gpu,
            direct_gpu,
            std::iter::empty(),
            None,
        ),
        WhisperLoadedF16WeightMode::ArenaCopy
    );
    assert_eq!(
        whisper_loaded_f16_weight_mode(
            GgmlCpuGraphBackend::Gpu,
            Some(&exactly_addressable_preference(ExecutionProvider::Vulkan)),
            Some(ExecutionPlacement::Hybrid),
            direct_gpu,
            direct_gpu,
            std::iter::empty(),
            None,
        ),
        WhisperLoadedF16WeightMode::ArenaCopy
    );
}

#[test]
fn same_retained_graph_serves_full_logits_and_native_first_max_plans() {
    use crate::ggml_runtime::{
        AutoGpuPolicy, GgmlDecodeOutputContract, GgmlDecodeOutputPlan, RequestBackendPreference,
        ResolvedFamilyRuntimeInput,
    };
    use crate::models::runtime_cache_coordinator::PackContentKey;

    let full = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
        Some(RequestBackendPreference::CpuOnly),
        AutoGpuPolicy::AllBackends,
        GgmlDecodeOutputContract::FullLogits,
    );
    let compact = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
        Some(RequestBackendPreference::CpuOnly),
        AutoGpuPolicy::AllBackends,
        GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
    );
    assert_eq!(full.output_plan(), GgmlDecodeOutputPlan::FullLogits);
    assert_eq!(
        compact.output_plan(),
        GgmlDecodeOutputPlan::NativeFirstMaxToken
    );

    let content = PackContentKey::new("sha256:whisper-output-plan-fixture");
    let lane = current_execution_lane_key(GgmlCpuGraphBackend::Cpu);
    let capacity = Seq2SeqResidentCapacity {
        self_attention_positions: 448,
        cross_attention_positions: 1500,
    };
    let weight_mode = WhisperLoadedF16WeightMode::ArenaCopy;
    // Production checkout does not take output_plan: the retained decoder
    // graph always materializes complete logits, so both plans share one owner.
    let decoder_key = |_plan: GgmlDecodeOutputPlan| -> WhisperDecoderPersistentSessionKey {
        (
            content.clone(),
            crate::StrongFileIdentity::test_fixture(1),
            lane.clone(),
            capacity,
            weight_mode,
        )
    };
    let unified_key = |_plan: GgmlDecodeOutputPlan| -> WhisperUnifiedPersistentSessionKey {
        (
            content.clone(),
            crate::StrongFileIdentity::test_fixture(1),
            lane.clone(),
            capacity,
            weight_mode,
        )
    };
    assert_eq!(
        decoder_key(full.output_plan()),
        decoder_key(compact.output_plan()),
        "whisper decoder owner must serve FullLogits and NativeFirstMaxToken with one retained graph"
    );
    assert_eq!(
        unified_key(full.output_plan()),
        unified_key(compact.output_plan()),
        "whisper unified owner must serve FullLogits and NativeFirstMaxToken with one retained graph"
    );
}

#[test]
fn encoder_loaded_f16_view_proof_rejects_converted_and_transposed_sources() {
    let make_tensor =
        |source_ggml_type, source_dims: Vec<u64>, payload| WhisperMaterializedTensor {
            slot: WhisperGgufTensorSlot::EncoderLayerSelfAttnQWeight { layer_idx: 0 },
            tensor_name: "model.encoder.layers.0.self_attn.q_proj.weight".to_string(),
            source_ggml_type,
            dims: source_dims.clone(),
            source_dims,
            num_elements: 6,
            payload,
        };

    let mut source_f16 = make_tensor(
        1,
        vec![2, 3],
        WhisperMaterializedTensorPayload::F16Bits(vec![0; 6].into()),
    );
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut source_f16, 2, 3)
        .expect("prepare source f16 input-output");
    assert!(source_f16.source_is_f16_input_output(2, 3));

    let mut converted_f32 = make_tensor(
        0,
        vec![2, 3],
        WhisperMaterializedTensorPayload::F32(vec![0.0; 6]),
    );
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut converted_f32, 2, 3)
        .expect("prepare converted f32");
    assert!(!converted_f32.source_is_f16_input_output(2, 3));

    let mut transposed_f16 = make_tensor(
        1,
        vec![3, 2],
        WhisperMaterializedTensorPayload::F16Bits(vec![0; 6].into()),
    );
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut transposed_f16, 2, 3)
        .expect("prepare transposed source f16");
    assert_eq!(transposed_f16.dims, vec![2, 3]);
    assert!(!transposed_f16.source_is_f16_input_output(2, 3));
}

#[test]
fn cuda_unified_owner_geometry_requires_large_depth_and_width() {
    assert!(
        WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 31,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1279,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES - 1),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: None,
        }
        .favors_cuda_unified_runtime()
    );
}

fn sha256_f32_le(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hex::encode(hasher.finalize())
}

#[derive(Debug, Clone)]
enum TestPreludeRunnerOutcome {
    Success,
}

struct TestPreludeRunner {
    called: Arc<AtomicBool>,
    outcome: TestPreludeRunnerOutcome,
}

impl WhisperEncoderPreludeRunner for TestPreludeRunner {
    fn runner_id(&self) -> &'static str {
        "test-whisper-encoder-prelude-runner-v0"
    }

    fn run_encoder_prelude(
        &self,
        _runtime_source: &GgmlRuntimeSource,
        _encoder_weights: &WhisperEncoderWeightBundle,
        plan: &WhisperEncoderPreludePlan,
        mel_input: &WhisperMelFeatureInput,
        _backend: GgmlCpuGraphBackend,
    ) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
        self.called.store(true, Ordering::SeqCst);
        match &self.outcome {
            TestPreludeRunnerOutcome::Success => {
                let output_hidden_f32 = vec![0.0; plan.output_frames * plan.output_hidden_size];
                assert_eq!(
                    mel_input.values_f32.len(),
                    plan.input_shape.mel_frames * plan.input_shape.mel_bins
                );
                Ok(WhisperEncoderPreludeSeamResult::GraphExecuted {
                    runner_id: self.runner_id(),
                    output_frames: plan.output_frames,
                    output_hidden_size: plan.output_hidden_size,
                    output_hidden_f32,
                })
            }
        }
    }
}

#[derive(Debug, Clone)]
enum TestEncoderGraphRunnerOutcome {
    Success,
}

struct TestEncoderGraphRunner {
    called: Arc<AtomicBool>,
    outcome: TestEncoderGraphRunnerOutcome,
}

impl WhisperEncoderGraphRunner for TestEncoderGraphRunner {
    fn runner_id(&self) -> &'static str {
        "test-whisper-encoder-graph-runner-v0"
    }

    fn run_encoder_graph(
        &self,
        input: WhisperEncoderGraphInput<'_>,
        _session: &mut WhisperEncoderPersistentStaticSession,
    ) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
        let plan = input.plan;
        let encoder_hidden_input_f32 = input.encoder_hidden_input_f32;
        self.called.store(true, Ordering::SeqCst);
        assert_eq!(
            encoder_hidden_input_f32.len(),
            plan.output_frames * plan.output_hidden_size
        );
        assert!(
            encoder_hidden_input_f32
                .iter()
                .all(|value| value.is_finite()),
            "encoder graph seam input must stay finite"
        );
        match &self.outcome {
            TestEncoderGraphRunnerOutcome::Success => {
                Ok(WhisperEncoderGraphSeamResult::GraphExecuted {
                    runner_id: self.runner_id(),
                    layer_count: plan.layers.len(),
                    output_frames: plan.output_frames,
                    output_hidden_size: plan.output_hidden_size,
                    output_hidden_f32: vec![0.0; plan.output_frames * plan.output_hidden_size],
                })
            }
        }
    }
}

#[derive(Debug, Clone)]
enum TestMelFeatureInputProviderOutcome {
    RealFrontend,
    ExtractionFailed { reason: String },
}

struct TestMelFeatureInputProvider {
    called: Arc<AtomicBool>,
    outcome: TestMelFeatureInputProviderOutcome,
}

impl WhisperMelFeatureInputProvider for TestMelFeatureInputProvider {
    fn provider_id(&self) -> &'static str {
        "test-whisper-mel-provider-v0"
    }

    fn prepare_mel_feature_input(
        &self,
        execution: &WhisperGgmlExecutionMetadata,
        prepared_audio: &GgmlAsrPreparedAudioView,
    ) -> Result<WhisperMelFeatureInput, WhisperGgmlExecutorError> {
        self.called.store(true, Ordering::SeqCst);
        match &self.outcome {
            TestMelFeatureInputProviderOutcome::RealFrontend => {
                let prepared_audio = crate::GgmlAsrPreparedAudio {
                    sample_rate_hz: prepared_audio.sample_rate_hz,
                    channels: prepared_audio.channels,
                    samples_f32: prepared_audio.samples_f32.to_vec(),
                };
                let mel_input = tiny_whisper_encoder_smoke_real_mel_input(
                    &prepared_audio,
                    execution.encoder_mels_count,
                )
                .map_err(|reason| {
                    WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                        reason: format!("provider='{}' {reason}", self.provider_id()),
                    }
                })?;
                Ok(WhisperMelFeatureInput {
                    source_label: mel_input.source_label,
                    shape: WhisperMelFeatureInputShape {
                        mel_bins: mel_input.mel_bins,
                        mel_frames: mel_input.mel_frames,
                    },
                    values_f32: mel_input.values_f32,
                })
            }
            TestMelFeatureInputProviderOutcome::ExtractionFailed { reason } => {
                Err(WhisperGgmlExecutorError::MelFeatureExtractionFailed {
                    reason: reason.clone(),
                })
            }
        }
    }
}

fn default_prepared_audio() -> GgmlAsrPreparedAudioView<'static> {
    let prepared = tiny_whisper_encoder_smoke_prepared_audio();
    GgmlAsrPreparedAudioView {
        sample_rate_hz: prepared.sample_rate_hz,
        channels: prepared.channels,
        samples_f32: prepared.samples_f32.into(),
    }
}

fn whisper_execution_and_tokenizer_fixture() -> (WhisperGgmlExecutionMetadata, WhisperTokenizer) {
    let mut values = std::collections::BTreeMap::new();
    values.insert(
        "general.architecture".to_string(),
        GgufMetadataValue::String("whisper".to_string()),
    );
    values.insert(
        "whisper.encoder.block_count".to_string(),
        GgufMetadataValue::U32(1),
    );
    values.insert(
        "whisper.encoder.embedding_length".to_string(),
        GgufMetadataValue::U32(4),
    );
    values.insert(
        "whisper.encoder.attention.head_count".to_string(),
        GgufMetadataValue::U32(2),
    );
    values.insert(
        "whisper.encoder.context_length".to_string(),
        GgufMetadataValue::U32(1500),
    );
    values.insert(
        "whisper.encoder.mels_count".to_string(),
        GgufMetadataValue::U32(80),
    );
    values.insert(
        "whisper.decoder.block_count".to_string(),
        GgufMetadataValue::U32(1),
    );
    values.insert(
        "whisper.decoder.embedding_length".to_string(),
        GgufMetadataValue::U32(4),
    );
    values.insert(
        "whisper.decoder.attention.head_count".to_string(),
        GgufMetadataValue::U32(2),
    );
    values.insert(
        "whisper.decoder.context_length".to_string(),
        GgufMetadataValue::U32(32),
    );
    values.insert("whisper.vocab_size".to_string(), GgufMetadataValue::U32(14));
    values.insert(
        TOKENIZER_GGML_MODEL_KEY.to_string(),
        GgufMetadataValue::String(TOKENIZER_GGML_MODEL_VALUE_GPT2.to_string()),
    );
    values.insert(
        TOKENIZER_GGML_TOKENS_KEY.to_string(),
        GgufMetadataValue::StringArray(vec![
            "\u{0120}".to_string(),
            "h".to_string(),
            "e".to_string(),
            "l".to_string(),
            "o".to_string(),
            "w".to_string(),
            "r".to_string(),
            "d".to_string(),
            "<|endoftext|>".to_string(),
            "<|startoftranscript|>".to_string(),
            "<|transcribe|>".to_string(),
            "<|notimestamps|>".to_string(),
            "<|startofprev|>".to_string(),
            "\u{010A}".to_string(),
        ]),
    );
    values.insert(
        TOKENIZER_GGML_MERGES_KEY.to_string(),
        GgufMetadataValue::StringArray(vec!["x y".to_string()]),
    );
    values.insert(
        TOKENIZER_GGML_SPECIAL_TOKEN_IDS_KEY.to_string(),
        GgufMetadataValue::U32Array(vec![8, 9, 10, 11, 12]),
    );
    values.insert(
        TOKENIZER_GGML_SOT_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(9),
    );
    values.insert(
        TOKENIZER_GGML_EOT_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(8),
    );
    values.insert(
        TOKENIZER_GGML_TRANSCRIBE_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(10),
    );
    values.insert(
        TOKENIZER_GGML_NO_TIMESTAMPS_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(11),
    );
    let metadata = GgufMetadata::from_values_for_test(values);
    let execution =
        validate_whisper_execution_metadata(&metadata).expect("validate whisper metadata");
    let tokenizer = WhisperTokenizer::from_gguf_metadata(&metadata).expect("load tokenizer");
    (execution, tokenizer)
}

#[cfg(target_endian = "little")]
#[test]
fn host_f16_quote_tracks_transposes_and_decoder_clones_keep_the_mapping() {
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    let services = NativeExecutionServices::for_local_process().expect("native services");
    let _scope = install_native_execution_services(&services);
    const FC1: &str = "model.encoder.layers.0.fc1.weight";
    const Q: &str = "model.decoder.layers.0.self_attn.q_proj.weight";
    let folder = tempfile::tempdir().unwrap();
    let prepare = |name: &str, dims: [u64; 2]| {
        let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture")
            .with_whisper_minimal_tokenizer()
            .with_tensor_f16(FC1)
            .with_tensor_shape(FC1, dims)
            .with_tensor_f16(Q);
        let path = folder.path().join(name);
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let source = validate_ggml_runtime_source_path(&path).unwrap();
        let preflight = GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
        let context = PreparedRuntimeQuoteContext {
            model_architecture: crate::WHISPER_GGML_ARCHITECTURE_ID,
            metadata: preflight.metadata(),
            tensor_index: preflight.tensor_index(),
            backend: GgmlCpuGraphBackend::Cpu,
        };
        let quote =
            WhisperPreparedRuntime::system_memory_quote(context, source.content_id()).unwrap();
        let runtime = PreparedRuntimeCache::<WhisperPreparedRuntime>::default()
            .get_or_try_insert_with(
                &source,
                context,
                || build_whisper_prepared_runtime(&preflight),
                whisper_runtime_cache_slot_unavailable,
                |err| panic!("unexpected admission error: {err}"),
            )
            .unwrap();
        let WhisperMaterializedTensorPayload::F16Bits(bits) =
            &runtime.encoder_weights.layers[0].fc1_weight.payload
        else {
            panic!("expected a F16 projection")
        };
        let decoder = &runtime.decoder_weights;
        let weights = decoder.graph_binding.layers[0]
            .self_attn_q_weight
            .as_ref()
            .unwrap();
        let payload = decoder
            .tensor_source
            .materialize_tensor_f16_bits(weights)
            .unwrap()
            .unwrap();
        assert_eq!(payload.retained_bytes(), 0);
        assert_eq!(
            payload.as_ptr(),
            decoder.tensor_source.tensors_f16_bits_by_name[Q].as_ptr()
        );
        let receipt = runtime.committed_requested_bytes();
        assert_eq!(
            receipt,
            quote
                .retained_bytes
                .max(runtime.retained_system_memory_bytes().unwrap())
        );
        (bits.retained_bytes(), quote.retained_bytes, receipt)
    };
    let native = prepare("native.gguf", [8, 32]);
    let transposed = prepare("transposed.gguf", [32, 8]);
    let extra = 8 * 32 * 2;
    assert_eq!(native.0, 0);
    assert_eq!(transposed.0, extra);
    assert_eq!(transposed.1 - native.1, extra as u64);
    assert_eq!(transposed.2 - native.2, extra as u64);
}

// Pinned to the reference platform — see
// GOLDEN_DIFF_TINY_WHISPER_DECODER_STEP_LOGITS_SHA256.
#[cfg(target_os = "macos")]
#[test]
fn golden_diff_tiny_imported_decoder_graph_executes_one_step() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-decoder-step.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let execution =
        validate_whisper_execution_metadata(&metadata).expect("validate whisper metadata");
    let tensor_index = load_whisper_tensor_index(&runtime_source).expect("load tensor index");
    let tensor_binding =
        bind_whisper_required_tensors(&tensor_index, &execution).expect("bind tensors");
    let tensor_reader =
        GgufTensorDataReader::from_runtime_source(&runtime_source).expect("create tensor reader");
    let decoder_weights = build_decoder_weight_seam(&tensor_reader, &tensor_binding.bindings)
        .expect("materialize decoder weights");

    let encoder_frames = 2usize;
    let encoder_hidden = execution.decoder_hidden_size;
    let encoder_hidden_f32 = (0..encoder_frames * encoder_hidden)
        .map(|idx| (idx as f32) * 0.001)
        .collect::<Vec<_>>();
    let token_count = 1usize;
    let plan = build_whisper_decoder_graph_plan(
        WhisperDecoderGraphMetadata {
            decoder_layers: execution.decoder_layers,
            decoder_hidden_size: execution.decoder_hidden_size,
            decoder_attention_heads: execution.decoder_attention_heads,
            vocab_size: execution.vocab_size,
            semantic_context_positions: execution.max_target_positions,
        },
        &decoder_weights.graph_binding,
        &decoder_weights.graph_materialization,
        WhisperDecoderGraphInputShape {
            token_count,
            encoder_frames,
            hidden_size: encoder_hidden,
        },
    )
    .expect("build decoder plan");
    let mut decoder_tensor_cache = WhisperDecoderExecutionTensorCache::default();
    let mut decoder_graph_runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).expect("decoder graph runner");
    let step_logits = run_whisper_decoder_step_ggml_v0(
        &execution,
        &decoder_weights,
        &plan,
        &WhisperDecoderGraphExecutionInput {
            decoder_prefix_tokens: vec![0_u32],
            encoder_hidden_state: encoder_hidden_f32,
            encoder_layout: WhisperDecoderHiddenStateLayout::SequenceHidden,
        },
        WhisperDecoderGraphExecutionConfig {
            attention_heads: execution.decoder_attention_heads,
            use_self_flash_attention: false,
            use_cross_flash_attention: false,
            collect_cross_attention: false,
            layer_norm_epsilon: 1.0e-5_f32,
        },
        &mut decoder_graph_runner,
        None,
        None,
        &mut decoder_tensor_cache,
        &WhisperDecoderStepSeamInput {
            encoder_frames,
            encoder_hidden_size: encoder_hidden,
            step_index: 0,
            position_offset: 0,
        },
    )
    .expect("decoder runner should execute one tiny step");

    assert_eq!(step_logits.logits.len(), execution.vocab_size);
    assert!(
        step_logits.logits.iter().all(|value| value.is_finite()),
        "decoder step logits must remain finite: {:?}",
        step_logits.logits
    );
    assert_eq!(
        sha256_f32_le(&step_logits.logits),
        GOLDEN_DIFF_TINY_WHISPER_DECODER_STEP_LOGITS_SHA256
    );
}

#[test]
fn whisper_preflight_fails_on_missing_metadata_before_encoder_prelude() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-metadata-missing.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_non_streaming_cpu("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let called = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(TestPreludeRunner {
        called: Arc::clone(&called),
        outcome: TestPreludeRunnerOutcome::Success,
    });
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        runner.as_ref(),
        Arc::new(graph_runner),
    )
    .expect_err("missing whisper metadata must fail preflight");

    match error {
        WhisperGgmlExecutorError::MissingRequiredMetadata { key } => {
            assert_eq!(key, "general.architecture");
        }
        other => panic!("unexpected error: {other}"),
    }
    assert_eq!(
        classify_whisper_execution_failure_stage(&error.to_string()),
        WhisperExecutionFailureStage::MetadataPreflight
    );
    assert!(
        !called.load(Ordering::SeqCst),
        "encoder prelude seam must not run when metadata preflight fails"
    );
    assert!(
        !mel_called.load(Ordering::SeqCst),
        "mel/input seam must not run when metadata preflight fails"
    );
}

#[test]
fn whisper_tensor_shape_mismatch_fails_before_encoder_prelude() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-shape-mismatch.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_shape_mismatch(
        "whisper-fixture",
        "model.encoder.conv1.weight",
        [3_u64, 3, 8],
    );
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let called = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(TestPreludeRunner {
        called: Arc::clone(&called),
        outcome: TestPreludeRunnerOutcome::Success,
    });
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        runner.as_ref(),
        Arc::new(graph_runner),
    )
    .expect_err("tensor shape mismatch must fail before prelude seam");

    assert!(matches!(
        error,
        WhisperGgmlExecutorError::InvalidRequiredTensor { .. }
    ));
    assert_eq!(
        classify_whisper_execution_failure_stage(&error.to_string()),
        WhisperExecutionFailureStage::TensorBindingPreflight
    );
    assert!(
        !called.load(Ordering::SeqCst),
        "encoder prelude seam must not run when tensor shape preflight fails"
    );
    assert!(
        !mel_called.load(Ordering::SeqCst),
        "mel/input seam must not run when tensor preflight fails"
    );
}

#[test]
fn whisper_tensor_type_mismatch_fails_before_encoder_prelude() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-type-mismatch.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_type_mismatch(
        "whisper-fixture",
        "model.encoder.conv1.bias",
    );
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let called = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(TestPreludeRunner {
        called: Arc::clone(&called),
        outcome: TestPreludeRunnerOutcome::Success,
    });
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        runner.as_ref(),
        Arc::new(graph_runner),
    )
    .expect_err("tensor type mismatch must fail before prelude seam");

    assert!(matches!(
        error,
        WhisperGgmlExecutorError::InvalidRequiredTensor { .. }
    ));
    let message = error.to_string();
    assert_eq!(
        classify_whisper_execution_failure_stage(&message),
        WhisperExecutionFailureStage::TensorBindingPreflight
    );
    assert!(
        message.contains("does not satisfy expected f32/f16/bf16"),
        "unexpected mismatch reason: {message}"
    );
    assert!(
        !called.load(Ordering::SeqCst),
        "encoder prelude seam must not run when tensor type preflight fails"
    );
    assert!(
        !mel_called.load(Ordering::SeqCst),
        "mel/input seam must not run when tensor preflight fails"
    );
}

#[test]
fn mel_feature_extraction_failure_fails_before_encoder_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-mel-seam.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let prelude_called = Arc::new(AtomicBool::new(false));
    let prelude_runner = TestPreludeRunner {
        called: Arc::clone(&prelude_called),
        outcome: TestPreludeRunnerOutcome::Success,
    };
    let graph_called = Arc::new(AtomicBool::new(false));
    let graph_runner = TestEncoderGraphRunner {
        called: Arc::clone(&graph_called),
        outcome: TestEncoderGraphRunnerOutcome::Success,
    };
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::ExtractionFailed {
            reason: "frontend fft failed".to_string(),
        },
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        &prelude_runner,
        Arc::new(graph_runner),
    )
    .expect_err("mel seam should fail closed");

    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::MelFeatureExtractionFailed { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::MelFeatureExtractionFailed { .. }
    ) {
        assert_eq!(
            classify_whisper_execution_failure_stage(&error.to_string()),
            WhisperExecutionFailureStage::MelFeature
        );
        assert!(mel_called.load(Ordering::SeqCst), "mel/input seam must run");
        assert!(
            !prelude_called.load(Ordering::SeqCst),
            "encoder prelude must not run when mel seam fails"
        );
        assert!(
            !graph_called.load(Ordering::SeqCst),
            "encoder graph must not run when mel seam fails"
        );
    }
}

#[test]
fn golden_diff_prepared_audio_real_mel_and_real_encoder_compute_reach_decoder_fail_closed() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-real-mel.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture")
        .with_whisper_minimal_tokenizer();
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");

    let prepared_audio = default_prepared_audio();
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::new(AtomicBool::new(false)),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let execution =
        validate_whisper_execution_metadata(&metadata).expect("metadata should be valid");
    let tensor_index = load_whisper_tensor_index(&runtime_source).expect("load tensor index");
    let tensor_binding =
        bind_whisper_required_tensors(&tensor_index, &execution).expect("bind tensors");
    let encoder_weights = materialize_whisper_encoder_weights(&runtime_source, &tensor_binding)
        .expect("materialize encoder");
    let mel_input = prepare_mel_feature_input_seam(&mel_provider, &execution, &prepared_audio)
        .expect("real frontend mel preparation");
    assert!(
        mel_input.values_f32.iter().all(|value| value.is_finite()),
        "mel values must stay finite"
    );
    let prelude_plan = build_whisper_encoder_prelude_plan(
        &tensor_binding.bindings,
        infer_encoder_prelude_input_shape_from_mel_input(&mel_input)
            .expect("infer prelude input shape"),
        execution.encoder_hidden_size,
        execution.encoder_mels_count,
    )
    .expect("build prelude plan");
    let prelude_result = run_encoder_prelude_seam(
        &runtime_source,
        &encoder_weights,
        &prelude_plan,
        &mel_input,
        &WhisperCpuEncoderPreludeComputeRunnerV0,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("run prelude seam");
    let smoke_shape = tiny_whisper_encoder_smoke_shape_for_default_fixture();
    let uncached = match prelude_result {
        WhisperEncoderPreludeSeamResult::GraphExecuted {
            output_frames,
            output_hidden_size,
            output_hidden_f32,
            ..
        } => {
            assert_eq!(output_frames, smoke_shape.output_frames);
            assert_eq!(output_hidden_size, smoke_shape.hidden_size);
            assert_tiny_whisper_encoder_output_shape_and_finite(&output_hidden_f32, smoke_shape);
            output_hidden_f32
        }
    };
    assert_eq!(
        sha256_f32_le(&TINY_WHISPER_PRELUDE),
        "1249053500204b8b7e4b08b54e42a7d557e3a1d507a51ff709953ef003c2e826"
    );
    assert_eq!(uncached.len(), TINY_WHISPER_PRELUDE.len());
    for (i, (&actual, expected)) in uncached.iter().zip(TINY_WHISPER_PRELUDE).enumerate() {
        let max_ulps = u32::from(i >= smoke_shape.hidden_size);
        assert!(
            actual.to_bits().abs_diff(expected.to_bits()) <= max_ulps,
            "prelude[{i}] expected {expected}, got {actual} (limit {max_ulps} ULP)"
        );
    }

    let mut cached_prelude = WhisperEncoderPreludeCachedRuntime::build(
        &encoder_weights,
        &prelude_plan,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("build cached prelude runtime");
    let first_cached = cached_prelude
        .run(&mel_input)
        .expect("run cached prelude first time");
    let second_cached = cached_prelude
        .run(&mel_input)
        .expect("reuse cached prelude second time");
    let (
        WhisperEncoderPreludeSeamResult::GraphExecuted {
            output_hidden_f32: first_values,
            ..
        },
        WhisperEncoderPreludeSeamResult::GraphExecuted {
            output_hidden_f32: second_values,
            ..
        },
    ) = (first_cached, second_cached);
    assert_eq!(
        first_values, second_values,
        "owner-thread cached prelude must be byte-identical across reuse"
    );
    assert_eq!(
        sha256_f32_le(&first_values),
        sha256_f32_le(&uncached),
        "cached and uncached preludes must be byte-identical"
    );

    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = Arc::clone(services.memory_broker());
    let _services_scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let system_domain = crate::device::execution_memory::MemoryDomainKey::SystemMemory;
    let preflight = GgufRuntimeSourcePreflight {
        runtime_source: runtime_source.clone(),
        metadata: Arc::new(metadata.clone()),
        tensor_index: Arc::new(tensor_index.clone()),
    };
    let prepared_owner = Arc::new(SystemMemoryOwner::without_allocation(
        build_whisper_prepared_runtime(&preflight).expect("build prepared runtime"),
    ));
    let executor = WhisperGgmlExecutor::default();
    let first_actor = checkout_whisper_encoder_runtime(
        &executor.encoder_runtimes,
        &runtime_source,
        Arc::clone(&prepared_owner),
        Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
        GgmlCpuGraphBackend::Cpu,
        WhisperLoadedF16WeightMode::ArenaCopy,
    )
    .expect("checkout first encoder actor");
    let first_actor_output = run_whisper_encoder_prelude_actor(
        &first_actor,
        Arc::clone(&prepared_owner),
        prelude_plan.clone(),
        mel_input.clone(),
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("run first actor prelude");
    let first_runtime_identity = first_actor
        .call_mut(|state| {
            state
                .prelude
                .as_ref()
                .map(|runtime| runtime as *const WhisperEncoderPreludeCachedRuntime as usize)
        })
        .expect("inspect first actor prelude")
        .expect("first actor must retain its prelude runtime");
    drop(first_actor);
    assert_eq!(executor.encoder_runtimes.usage_for_test(), (1, 0));
    let after_first = broker.usage(&system_domain);

    let second_actor = checkout_whisper_encoder_runtime(
        &executor.encoder_runtimes,
        &runtime_source,
        Arc::clone(&prepared_owner),
        Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
        GgmlCpuGraphBackend::Cpu,
        WhisperLoadedF16WeightMode::ArenaCopy,
    )
    .expect("checkout returned encoder actor");
    let second_actor_output = run_whisper_encoder_prelude_actor(
        &second_actor,
        Arc::clone(&prepared_owner),
        prelude_plan.clone(),
        mel_input.clone(),
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("run cached actor prelude");
    let second_runtime_identity = second_actor
        .call_mut(|state| {
            state
                .prelude
                .as_ref()
                .map(|runtime| runtime as *const WhisperEncoderPreludeCachedRuntime as usize)
        })
        .expect("inspect cached actor prelude")
        .expect("cached actor must retain its prelude runtime");
    assert_eq!(second_runtime_identity, first_runtime_identity);
    assert_eq!(second_actor_output, first_actor_output);
    drop(second_actor);
    assert_eq!(executor.encoder_runtimes.usage_for_test(), (1, 0));
    assert_eq!(broker.usage(&system_domain), after_first);

    let output = execute_whisper_ggml_non_streaming_cpu(
        &builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &prepared_audio,
        &mel_provider,
        &WhisperCpuEncoderPreludeComputeRunnerV0,
        Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
    );
    match output {
        Ok(text) => {
            assert!(
                !text.trim().is_empty(),
                "decoder graph + tokenizer path should not emit empty text"
            );
        }
        Err(error) => {
            assert!(
                matches!(
                    error,
                    WhisperGgmlExecutorError::DecoderNoEotBeforeMaxTokens { .. }
                        | WhisperGgmlExecutorError::DecoderInvalidTokenDecode { .. }
                        | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
                        | WhisperGgmlExecutorError::DecoderGraphUnsupported { .. }
                        | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                        | WhisperGgmlExecutorError::TokenizerMissing { .. }
                ),
                "unexpected decoder-stage fail-closed error: {error}"
            );
            assert!(
                matches!(
                    classify_whisper_execution_failure_stage(&error.to_string()),
                    WhisperExecutionFailureStage::MetadataPreflight
                        | WhisperExecutionFailureStage::EncoderExecuted
                        | WhisperExecutionFailureStage::Unknown
                ),
                "unexpected failure stage: {error}"
            );
        }
    }
}

#[test]
fn invalid_sample_rate_fails_closed_before_encoder_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-invalid-sample-rate.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");

    let prelude_called = Arc::new(AtomicBool::new(false));
    let prelude_runner = TestPreludeRunner {
        called: Arc::clone(&prelude_called),
        outcome: TestPreludeRunnerOutcome::Success,
    };
    let graph_called = Arc::new(AtomicBool::new(false));
    let graph_runner = TestEncoderGraphRunner {
        called: Arc::clone(&graph_called),
        outcome: TestEncoderGraphRunnerOutcome::Success,
    };
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let mut invalid_audio = default_prepared_audio();
    invalid_audio.sample_rate_hz = 8_000;

    let error = execute_whisper_ggml_non_streaming_cpu(
        &builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &invalid_audio,
        &mel_provider,
        &prelude_runner,
        Arc::new(graph_runner),
    )
    .expect_err("invalid sample rate must fail before encoder execution");
    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
    ) {
        let message = error.to_string();
        assert!(
            message.contains("sample_rate_hz=8000"),
            "unexpected error: {message}"
        );
        assert_eq!(
            classify_whisper_execution_failure_stage(&message),
            WhisperExecutionFailureStage::MelFeature
        );
        assert!(mel_called.load(Ordering::SeqCst), "mel seam must run");
        assert!(
            !prelude_called.load(Ordering::SeqCst),
            "encoder prelude must not run for invalid sample rate"
        );
        assert!(
            !graph_called.load(Ordering::SeqCst),
            "encoder graph must not run for invalid sample rate"
        );
    }
}

#[test]
fn nan_audio_fails_closed_before_encoder_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-nan-audio.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");

    let prelude_called = Arc::new(AtomicBool::new(false));
    let prelude_runner = TestPreludeRunner {
        called: Arc::clone(&prelude_called),
        outcome: TestPreludeRunnerOutcome::Success,
    };
    let graph_called = Arc::new(AtomicBool::new(false));
    let graph_runner = TestEncoderGraphRunner {
        called: Arc::clone(&graph_called),
        outcome: TestEncoderGraphRunnerOutcome::Success,
    };
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let mut nan_samples = default_prepared_audio().samples_f32.to_vec();
    nan_samples[5] = f32::NAN;
    let nan_audio = GgmlAsrPreparedAudioView::mono_16khz(nan_samples);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &nan_audio,
        &mel_provider,
        &prelude_runner,
        Arc::new(graph_runner),
    )
    .expect_err("non-finite audio must fail before encoder execution");
    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
    ) {
        let message = error.to_string();
        assert!(
            message.contains("samples_f32 contains non-finite values"),
            "unexpected error: {message}"
        );
        assert_eq!(
            classify_whisper_execution_failure_stage(&message),
            WhisperExecutionFailureStage::MelFeature
        );
        assert!(mel_called.load(Ordering::SeqCst), "mel seam must run");
        assert!(
            !prelude_called.load(Ordering::SeqCst),
            "encoder prelude must not run for non-finite audio"
        );
        assert!(
            !graph_called.load(Ordering::SeqCst),
            "encoder graph must not run for non-finite audio"
        );
    }
}

#[test]
fn unsupported_primitive_fixture_fails_closed_with_real_prelude_runner() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-prelude-capacity.gguf");
    let spec =
        TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_unsupported_primitive("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);
    let runner = WhisperCpuEncoderPreludeComputeRunnerV0;
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::new(AtomicBool::new(false)),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        &runner,
        Arc::new(graph_runner),
    )
    .expect_err("fixture should force unsupported prelude primitive");

    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::EncoderPreludePrimitiveUnsupported { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::EncoderPreludePrimitiveUnsupported { .. }
    ) {
        let message = error.to_string();
        assert_eq!(
            classify_whisper_execution_failure_stage(&message),
            WhisperExecutionFailureStage::EncoderPrelude
        );
        assert!(
            message.contains("encoder.positional_embedding.slice"),
            "unexpected error: {message}"
        );
    }
}

#[test]
fn decode_generated_token_step_cap_is_bounded() {
    let cap =
        decode_generated_token_step_cap(448, 4).expect("cap should be derived from ctx budget");
    assert_eq!(cap, WHISPER_DEFAULT_DECODE_MAX_GENERATED_TOKENS_CAP);

    let cap = decode_generated_token_step_cap(64, 4).expect("cap should respect tiny budget");
    assert_eq!(cap, 60);
}

#[test]
fn decode_generated_token_step_cap_fails_when_prompt_exhausts_context() {
    let error = decode_generated_token_step_cap(8, 8).expect_err("zero budget should fail");
    assert!(matches!(
        error,
        WhisperGgmlExecutorError::DecoderGraphUnsupported { .. }
    ));
}

#[test]
fn build_whisper_initial_prompt_tokens_appends_encoded_prompt_text() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions::from_transcription_request(
        None,
        Some(" hello world ".to_string()),
        None,
    );
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let encoded_prompt = tokenizer
        .encode_prompt_text("hello world")
        .expect("encode prompt");

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");

    assert_eq!(&initial_prompt_tokens[..prefix.len()], prefix.as_slice());
    assert_eq!(
        &initial_prompt_tokens[prefix.len()..],
        encoded_prompt.as_slice()
    );
}

#[test]
fn build_whisper_initial_prompt_tokens_truncates_prompt_to_context_tail() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let repeated_prompt = std::iter::repeat_n(" hello world", 128).collect::<String>();
    let request_options = GgmlAsrExecutionOptions::from_transcription_request(
        None,
        Some(repeated_prompt.clone()),
        None,
    );
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let encoded_prompt = tokenizer
        .encode_prompt_text("hello world hello world hello world")
        .expect("sanity encode prompt");
    assert!(
        !encoded_prompt.is_empty(),
        "fixture prompt tokens must be non-empty"
    );

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");

    let max_prompt_tokens = execution
        .max_target_positions
        .saturating_sub(prefix.len())
        .saturating_sub(1);
    assert_eq!(
        initial_prompt_tokens.len(),
        prefix.len() + max_prompt_tokens
    );
    let full_prompt_tokens = tokenizer
        .encode_prompt_text(repeated_prompt.trim())
        .expect("encode full repeated prompt");
    assert!(full_prompt_tokens.len() > max_prompt_tokens);
    assert_eq!(
        &initial_prompt_tokens[prefix.len()..],
        &full_prompt_tokens[full_prompt_tokens.len() - max_prompt_tokens..]
    );
}

#[test]
fn build_whisper_initial_prompt_tokens_caps_longform_prompt_tail() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let repeated_prompt = std::iter::repeat_n(" hello world", 128).collect::<String>();
    let request_options = GgmlAsrExecutionOptions::from_transcription_request(
        None,
        Some(repeated_prompt.clone()),
        Some(crate::LongFormOptions::default()),
    );
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let prev_token_id = tokenizer
        .token_id_by_content("<|startofprev|>")
        .expect("fixture prev token");
    let full_prompt_tokens = tokenizer
        .encode_prompt_text(repeated_prompt.trim())
        .expect("encode full repeated prompt");

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");
    let expected_tail = execution
        .max_target_positions
        .saturating_sub(prefix.len())
        .saturating_sub(1)
        .saturating_sub(1)
        .min(WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT);

    assert_eq!(
        initial_prompt_tokens.len(),
        prefix.len() + expected_tail + 1
    );
    assert_eq!(initial_prompt_tokens[0], prev_token_id);
    assert_eq!(
        &initial_prompt_tokens[1..1 + expected_tail],
        &full_prompt_tokens[full_prompt_tokens.len() - expected_tail..]
    );
    assert_eq!(
        &initial_prompt_tokens[1 + expected_tail..],
        prefix.as_slice()
    );
}

#[test]
fn build_whisper_initial_prompt_tokens_prefers_direct_prompt_token_ids() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let direct_prompt_tokens = vec![9, 10, 11, 12];
    let request_options = GgmlAsrExecutionOptions {
        prompt: Some("hello world".to_string()),
        prompt_token_ids: Some(direct_prompt_tokens.clone()),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let prev_token_id = tokenizer
        .token_id_by_content("<|startofprev|>")
        .expect("fixture prev token");

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");

    assert_eq!(initial_prompt_tokens[0], prev_token_id);
    assert_eq!(
        &initial_prompt_tokens[1..1 + direct_prompt_tokens.len()],
        direct_prompt_tokens.as_slice()
    );
    assert_eq!(
        &initial_prompt_tokens[1 + direct_prompt_tokens.len()..],
        prefix.as_slice()
    );
}

#[test]
fn diarization_forced_word_anchors_keep_whisper_decode_path_identical() {
    // F1 regression: word timestamps forced solely for diarization must not
    // switch the whisper decode path (cross flash attention off +
    // cross-attention collection on), because that perturbs the transcript via
    // FP accumulation differences between diarize on/off.
    let plain = GgmlAsrExecutionOptions::default();
    let diarize_forced = GgmlAsrExecutionOptions {
        word_timestamps: true,
        word_timestamps_forced_for_diarization: true,
        ..GgmlAsrExecutionOptions::default()
    };
    let user_requested = GgmlAsrExecutionOptions {
        word_timestamps: true,
        ..GgmlAsrExecutionOptions::default()
    };

    assert_eq!(
        whisper_word_timestamp_mode(&plain),
        WhisperWordTimestampMode::Off
    );
    assert_eq!(
        whisper_word_timestamp_mode(&diarize_forced),
        WhisperWordTimestampMode::PostHocAnchors
    );
    assert_eq!(
        whisper_word_timestamp_mode(&user_requested),
        WhisperWordTimestampMode::CrossAttention
    );

    for cross_flash_enabled in [false, true] {
        // Diarize-forced anchors: decoder flags byte-identical to a plain run.
        assert_eq!(
            whisper_decoder_cross_attention_flags(cross_flash_enabled, &diarize_forced),
            whisper_decoder_cross_attention_flags(cross_flash_enabled, &plain),
            "diarize-forced word anchors must not alter the decode path (cross_flash_enabled={cross_flash_enabled})"
        );
        // User-requested word timestamps keep the higher-fidelity
        // cross-attention behavior: collection on, cross flash attention off.
        assert_eq!(
            whisper_decoder_cross_attention_flags(cross_flash_enabled, &user_requested),
            (false, true)
        );
    }
}

#[test]
fn build_whisper_carry_prompt_token_ids_keeps_last_longform_tail() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions {
        rumble: Default::default(),
        language: None,
        task: crate::TranscriptionTask::Transcribe,
        prompt: None,
        prompt_token_ids: Some((1..=40).collect()),
        phrase_bias: None,
        inference_threads: None,
        word_timestamps: false,
        word_timestamps_forced_for_diarization: false,
        in_decoder_speakers: false,
        longform: Some(crate::LongFormOptions::default()),
        longform_chunk_count_hint: None,
        concurrent_slice_width: 0,
        auto_prefer_cpu_decoder_for_multichunk_metal: false,
        serve_batch: crate::models::serve_batch_env::ServeBatchPolicy::serial(),
        runtime_build_identity: None,
        adapter_path: None,
    };

    let carry_prompt_token_ids =
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &[41, 42, 43, 44])
            .expect("carry prompt tokens")
            .expect("carry prompt token ids");

    assert_eq!(
        carry_prompt_token_ids.len(),
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT
    );
    assert_eq!(
        carry_prompt_token_ids.as_slice(),
        &(13..=44).collect::<Vec<_>>()
    );
}

#[test]
fn whisper_prompt_bounds_separate_current_prompt_from_future_carry() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![1, 2, 3, 4]),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };
    let exact_only = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &request_options,
        0,
    )
    .expect("exact prompt bound");
    assert_eq!(exact_only.logical, exact_only.stable);

    let with_carry = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &request_options,
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    )
    .expect("stable carry bound");
    assert_eq!(with_carry.logical, exact_only.logical);
    assert!(with_carry.stable > with_carry.logical);
}

#[test]
fn whisper_prompt_bounds_respect_mode_and_carry_as_independent_switches() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let fixed_without_carry = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![1, 2, 3, 4]),
        longform: Some(crate::LongFormOptions {
            mode: crate::LongFormMode::Fixed,
            carry_prompt_across_slices: false,
            ..crate::LongFormOptions::default()
        }),
        ..GgmlAsrExecutionOptions::default()
    };
    let fixed = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &fixed_without_carry,
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    )
    .expect("fixed prompt bound");
    assert_eq!(fixed.stable, fixed.logical);

    let disabled = GgmlAsrExecutionOptions {
        longform: Some(crate::LongFormOptions {
            mode: crate::LongFormMode::Off,
            ..crate::LongFormOptions::default()
        }),
        ..fixed_without_carry
    };
    let off = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &disabled,
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    )
    .expect("disabled prompt bound");
    assert_eq!(off.stable, off.logical);
    assert_eq!(
        fixed.logical,
        off.logical + 1,
        "only active long-form adds <|startofprev|>"
    );
}

#[test]
fn whisper_carry_producer_honors_the_effective_carry_switch() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions {
        longform: Some(crate::LongFormOptions {
            carry_prompt_across_slices: false,
            ..crate::LongFormOptions::default()
        }),
        ..GgmlAsrExecutionOptions::default()
    };
    assert_eq!(
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &[1, 2, 3])
            .expect("disabled carry is valid"),
        None
    );
}

#[test]
fn whisper_serve_batch_requires_planner_reusable_graph() {
    let request_options = GgmlAsrExecutionOptions {
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    assert!(!whisper_can_use_serve_batch(
        crate::ggml_runtime::GgmlDecodeReuseMode::FreshGraph,
        &request_options,
        GgmlCpuGraphBackend::Gpu
    ));
    assert!(whisper_can_use_serve_batch(
        crate::ggml_runtime::GgmlDecodeReuseMode::ReusableGraph,
        &request_options,
        GgmlCpuGraphBackend::Gpu
    ));
}

#[test]
fn whisper_serve_batch_rejects_unproven_reuse() {
    let request_options = GgmlAsrExecutionOptions::default();
    assert!(!whisper_can_use_serve_batch(
        crate::ggml_runtime::GgmlDecodeReuseMode::FreshGraph,
        &request_options,
        GgmlCpuGraphBackend::Gpu
    ));
}

#[test]
fn metal_batch_preserves_language_probe_and_requested_alignment() {
    let may_batch = |options: &GgmlAsrExecutionOptions| {
        whisper_can_use_serve_batch(
            GgmlDecodeReuseMode::ReusableGraph,
            options,
            GgmlCpuGraphBackend::Metal,
        )
    };
    let mut options = GgmlAsrExecutionOptions::default();
    assert!(!may_batch(&options));
    options.language = Some(" ".into());
    assert!(!may_batch(&options));
    options.language = Some("en".into());
    assert!(may_batch(&options));
    options.word_timestamps = true;
    assert!(!may_batch(&options));
    options.word_timestamps_forced_for_diarization = true;
    assert!(may_batch(&options));
}

#[test]
fn decoder_quantized_tensor_is_indexed_in_quantized_source_map() {
    let mut tensors_f32_by_name = HashMap::new();
    let mut tensors_f16_bits_by_name = HashMap::new();
    let mut tensors_quantized_by_name = HashMap::new();
    insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        WhisperMaterializedTensor {
            slot: WhisperGgufTensorSlot::DecoderLayerSelfAttnQWeight { layer_idx: 0 },
            tensor_name: "model.decoder.layers.0.self_attn.q_proj.weight".to_string(),
            source_ggml_type: 8,
            source_dims: vec![2, 2],
            dims: vec![2, 2],
            num_elements: 4,
            payload: WhisperMaterializedTensorPayload::Quantized {
                ggml_type: 8,
                bytes: vec![1, 2, 3, 4].into(),
            },
        },
    )
    .expect("quantized decoder tensor should be indexed");
    assert!(tensors_f32_by_name.is_empty());
    assert!(tensors_f16_bits_by_name.is_empty());
    let (ggml_type, bytes) = tensors_quantized_by_name
        .get("model.decoder.layers.0.self_attn.q_proj.weight")
        .expect("quantized map must include tensor");
    assert_eq!(*ggml_type, 8);
    assert_eq!(&bytes[..], &[1, 2, 3, 4]);
}

#[test]
fn decoder_quantized_tensor_with_empty_bytes_fails_closed() {
    let mut tensors_f32_by_name = HashMap::new();
    let mut tensors_f16_bits_by_name = HashMap::new();
    let mut tensors_quantized_by_name = HashMap::new();
    let error = insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        WhisperMaterializedTensor {
            slot: WhisperGgufTensorSlot::DecoderLayerSelfAttnQWeight { layer_idx: 0 },
            tensor_name: "model.decoder.layers.0.self_attn.q_proj.weight".to_string(),
            source_ggml_type: 8,
            source_dims: vec![2, 2],
            dims: vec![2, 2],
            num_elements: 4,
            payload: WhisperMaterializedTensorPayload::Quantized {
                ggml_type: 8,
                bytes: Vec::new().into(),
            },
        },
    )
    .expect_err("empty quantized bytes must fail closed");
    assert!(matches!(
        error,
        WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
    ));
    assert!(
        error
            .to_string()
            .contains("materialized quantized type 8 with empty bytes"),
        "unexpected error: {error}"
    );
}

#[test]
fn encoder_graph_upload_bytes_after_prepare_outputs_remains_supported() {
    const TEST_GGML_TYPE_F16: i32 = 1;
    let mut runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).expect("runner");
    let mut graph = runner.start_graph();
    let output = graph.new_tensor_1d_f32(1, "output").expect("output tensor");
    let quantized_weight = graph
        .new_tensor_2d_typed(32, 1, TEST_GGML_TYPE_F16, "quantized_weight")
        .expect("quantized tensor");
    graph.set_input(output).expect("output input");
    graph.set_input(quantized_weight).expect("quantized input");
    graph.set_output(output).expect("set output");
    graph
        .prepare_outputs_for_upload(&[output])
        .expect("prepare outputs");

    let uploads = vec![
        WhisperEncoderGraphUpload::f32_owned(output, vec![0.0], "output"),
        WhisperEncoderGraphUpload::bytes(
            quantized_weight,
            vec![0_u8; 32 * std::mem::size_of::<u16>()].into(),
            "quantized_weight",
        ),
    ];
    upload_encoder_graph_inputs(&mut graph, uploads).expect("upload bytes payload");

    let out = graph.compute_output_f32(output, 1).expect("compute output");
    assert_eq!(out, vec![0.0]);
}

#[test]
fn large_cuda_server_request_shares_one_pack_before_batch_checkout() {
    let large = WhisperUnifiedRuntimeGeometry {
        decoder_layers: 32,
        decoder_hidden_size: 1280,
        tensor_storage_bytes: Some(3_090_000_000),
    };
    let cuda = Some(ExecutionProvider::Cuda);
    assert!(prefer_shared_cuda_weights(true, cuda, large));
    assert!(!prefer_shared_cuda_weights(false, cuda, large));
    for other in [
        None,
        Some(ExecutionProvider::Vulkan),
        Some(ExecutionProvider::Hip),
    ] {
        assert!(!prefer_shared_cuda_weights(true, other, large));
    }
    for bytes in [None, Some(960_000_000)] {
        assert!(!prefer_shared_cuda_weights(
            true,
            cuda,
            WhisperUnifiedRuntimeGeometry {
                tensor_storage_bytes: bytes,
                ..large
            }
        ));
    }
}
