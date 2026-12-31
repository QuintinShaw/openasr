use super::*;
use crate::models::whisper::ggml_tensor_binding::WhisperGgufTensorSlot;
use crate::models::whisper::tokenizer::WhisperPrefixSpec;
use crate::models::whisper::tokenizer::{
    TOKENIZER_GGML_EOT_TOKEN_ID_KEY, TOKENIZER_GGML_MERGES_KEY, TOKENIZER_GGML_MODEL_KEY,
    TOKENIZER_GGML_MODEL_VALUE_GPT2, TOKENIZER_GGML_NO_TIMESTAMPS_TOKEN_ID_KEY,
    TOKENIZER_GGML_SOT_TOKEN_ID_KEY, TOKENIZER_GGML_SPECIAL_TOKEN_IDS_KEY,
    TOKENIZER_GGML_TOKENS_KEY, TOKENIZER_GGML_TRANSCRIBE_TOKEN_ID_KEY,
};
use crate::testing::{TinyGgufFixtureSpec, write_tiny_gguf_runtime_source};
use crate::{GgufMetadata, GgufMetadataValue, validate_ggml_runtime_source_path};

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
// Full logits from the original non-resident CPU step. The production path
// rounds KV to F16; compare each logit rather than hashing platform-specific
// floating-point reductions or recording the implementation under test.
const TINY_DECODER_STEP_LOGITS: [f32; 64] = [
    61.08313,
    -15.1604805,
    4.5584497,
    60.51955,
    -15.724058,
    3.994873,
    59.95597,
    -16.287636,
    3.4312947,
    59.392395,
    -16.851215,
    2.8677173,
    58.828815,
    -17.414793,
    2.3041382,
    58.265236,
    -17.978373,
    1.7405578,
    57.70166,
    -18.541948,
    1.176982,
    57.13808,
    -19.105528,
    0.6134027,
    56.5745,
    -19.669106,
    0.049825072,
    56.010925,
    -20.232685,
    -0.5137534,
    55.447346,
    -20.796263,
    -1.077332,
    54.883766,
    -21.35984,
    -1.6409094,
    54.32019,
    -21.92342,
    -2.2044878,
    53.75661,
    -22.486998,
    -2.7680671,
    53.19303,
    -23.050575,
    -3.3316455,
    52.629456,
    -23.614155,
    -3.8952236,
    52.06588,
    -24.177732,
    -4.4588013,
    51.5023,
    -24.74131,
    -5.0223784,
    50.93872,
    -25.304888,
    -5.585959,
    50.375145,
    -25.868467,
    -6.1495366,
    49.811565,
    -26.432045,
    -6.7131133,
    49.247986,
];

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
        let mode = |pref, place, enc, dec, types: &[i32]| {
            whisper_loaded_f16_weight_mode(
                config.backend,
                pref,
                place,
                enc,
                dec,
                types.iter().copied(),
            )
        };
        let pref = Some(preference);
        let place = Some(placement);
        assert_eq!(mode(pref, place, config, config, &float), LoadedView);
        for types in [
            &[][..],
            &[GGML_TYPE_F32],
            &[GGML_TYPE_F16, GGML_TYPE_Q8_0],
            &[GGML_TYPE_F16, -1],
        ] {
            assert_eq!(mode(pref, place, config, config, types), ArenaCopy);
        }
        let other = if config.backend == cpu.backend {
            metal
        } else {
            cpu
        };
        assert_eq!(mode(pref, place, other, config, &float), ArenaCopy);
        assert_eq!(mode(pref, place, config, other, &float), ArenaCopy);
        assert_eq!(mode(None, place, config, config, &float), ArenaCopy);
        assert_eq!(
            mode(
                pref,
                Some(ExecutionPlacement::Hybrid),
                config,
                config,
                &float
            ),
            ArenaCopy
        );
        let wrong = if config.backend == cpu.backend {
            &metal_pref
        } else {
            &cpu_pref
        };
        assert_eq!(mode(Some(wrong), place, config, config, &float), ArenaCopy);
    }
    let scheduled = GgmlCpuGraphConfig {
        use_scheduler: true,
        ..metal
    };
    for (encoder, decoder) in [(scheduled, metal), (metal, scheduled)] {
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                metal.backend,
                Some(&metal_pref),
                Some(ExecutionPlacement::FullDevice),
                encoder,
                decoder,
                float.into_iter(),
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
            ),
            WhisperLoadedF16WeightMode::LoadedView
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
        ),
        WhisperLoadedF16WeightMode::ArenaCopy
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
        let runtime = build_whisper_prepared_runtime(&preflight).unwrap();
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
        let retained = runtime.retained_system_memory_bytes().unwrap();
        assert!(retained <= quote.retained_bytes);
        (bits.retained_bytes(), quote.retained_bytes, retained)
    };
    let native = prepare("native.gguf", [8, 32]);
    let transposed = prepare("transposed.gguf", [32, 8]);
    let extra = 8 * 32 * 2;
    assert_eq!(native.0, 0);
    assert_eq!(transposed.0, extra);
    assert_eq!(transposed.1 - native.1, extra as u64);
    assert_eq!(transposed.2 - native.2, extra as u64);
}

#[test]
fn golden_diff_tiny_imported_decoder_graph_executes_one_step() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-decoder-step.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let preflight = GgufRuntimeSourcePreflight::from_runtime_source(&runtime_source)
        .expect("preflight decoder fixture");
    let execution = validate_whisper_execution_metadata(preflight.metadata())
        .expect("validate whisper metadata");
    let tensor_binding =
        bind_whisper_required_tensors(preflight.tensor_index(), &execution).expect("bind tensors");
    let tensor_reader =
        build_runtime_tensor_reader_from_preflight(&preflight).expect("create tensor reader");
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
    let persistent = WhisperDecoderPersistentWeightCache::build_static_stage(
        &mut decoder_graph_runner,
        &plan,
        &decoder_weights.tensor_source,
        &mut decoder_tensor_cache,
        execution.max_target_positions,
        &preflight,
    )
    .expect("build decoder static stage");
    persistent
        .populate_cross_attention_stage(
            &mut decoder_graph_runner,
            &plan,
            &encoder_hidden_f32,
            WhisperDecoderHiddenStateLayout::SequenceHidden,
        )
        .expect("populate decoder cross attention");
    let self_kv = WhisperDecoderSelfKvCacheState::new();
    let step_logits = run_whisper_decoder_step_ggml_v0(
        &execution,
        &decoder_weights,
        &plan,
        &WhisperDecoderGraphExecutionInput {
            decoder_prefix_tokens: vec![0_u32],
        },
        WhisperDecoderGraphExecutionConfig {
            attention_heads: execution.decoder_attention_heads,
            use_self_flash_attention: false,
            use_cross_flash_attention: false,
            collect_cross_attention: false,
            layer_norm_epsilon: 1.0e-5_f32,
        },
        &mut decoder_graph_runner,
        &persistent,
        &self_kv,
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
    assert_eq!(step_logits.logits.len(), TINY_DECODER_STEP_LOGITS.len());
    for (i, (&actual, expected)) in step_logits
        .logits
        .iter()
        .zip(TINY_DECODER_STEP_LOGITS)
        .enumerate()
    {
        assert!(
            (actual - expected).abs() <= 1.0e-3,
            "logit[{i}] expected {expected}, got {actual}"
        );
    }
    assert!(
        step_logits.logits[1..]
            .iter()
            .all(|&value| value < step_logits.logits[0])
    );
}

#[test]
fn decoder_logits_match_across_resident_kv_capacities() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("whisper-kv.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_layers("whisper-fixture", 1, 2);
    write_tiny_gguf_runtime_source(&path, &spec).unwrap();
    let source = validate_ggml_runtime_source_path(&path).unwrap();
    let proof = GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
    let execution = validate_whisper_execution_metadata(proof.metadata()).unwrap();
    let binding = bind_whisper_required_tensors(proof.tensor_index(), &execution).unwrap();
    let reader = build_runtime_tensor_reader_from_preflight(&proof).unwrap();
    let weights = build_decoder_weight_seam(&reader, &binding.bindings).unwrap();
    let frames = 2;
    let hidden = execution.decoder_hidden_size;
    let encoded: Vec<_> = (0..frames * hidden).map(|i| i as f32 * 0.001).collect();
    let plan = build_whisper_decoder_graph_plan(
        WhisperDecoderGraphMetadata {
            decoder_layers: execution.decoder_layers,
            decoder_hidden_size: hidden,
            decoder_attention_heads: execution.decoder_attention_heads,
            vocab_size: execution.vocab_size,
            semantic_context_positions: execution.max_target_positions,
        },
        &weights.graph_binding,
        &weights.graph_materialization,
        WhisperDecoderGraphInputShape {
            token_count: 1,
            encoder_frames: frames,
            hidden_size: hidden,
        },
    )
    .unwrap();
    let run = |capacity| {
        let mut tensors = WhisperDecoderExecutionTensorCache::default();
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).unwrap();
        let cache = WhisperDecoderPersistentWeightCache::build_static_stage(
            &mut runner,
            &plan,
            &weights.tensor_source,
            &mut tensors,
            capacity,
            &proof,
        )
        .unwrap();
        cache
            .populate_cross_attention_stage(
                &mut runner,
                &plan,
                &encoded,
                WhisperDecoderHiddenStateLayout::SequenceHidden,
            )
            .unwrap();
        let mut state = WhisperDecoderSelfKvCacheState::new();
        let mut results = Vec::new();
        for position in 0..3 {
            let step = run_whisper_decoder_step_ggml_v0(
                &execution,
                &weights,
                &plan,
                &WhisperDecoderGraphExecutionInput {
                    decoder_prefix_tokens: vec![position as u32],
                },
                WhisperDecoderGraphExecutionConfig {
                    attention_heads: execution.decoder_attention_heads,
                    use_self_flash_attention: false,
                    use_cross_flash_attention: false,
                    collect_cross_attention: false,
                    layer_norm_epsilon: 1.0e-5,
                },
                &mut runner,
                &cache,
                &state,
                &mut tensors,
                &WhisperDecoderStepSeamInput {
                    encoder_frames: frames,
                    encoder_hidden_size: hidden,
                    step_index: position,
                    position_offset: position,
                },
            )
            .unwrap();
            results.push(step.logits);
            state.advance(1);
        }
        results
    };
    let small = run(4);
    let large = run(8);
    for (small_step, large_step) in small.iter().zip(&large) {
        assert_eq!(small_step.len(), large_step.len());
        for (small_logit, large_logit) in small_step.iter().zip(large_step) {
            assert!(
                (small_logit - large_logit).abs() < 1.0e-4,
                "small={small_logit}, large={large_logit}"
            );
        }
    }

    let prelude = build_whisper_encoder_prelude_plan(
        &binding.bindings,
        super::super::ggml_encoder_prelude::WhisperEncoderPreludeInputShape {
            mel_bins: execution.encoder_mels_count,
            mel_frames: 4,
        },
        execution.encoder_hidden_size,
        execution.encoder_mels_count,
    )
    .unwrap();
    assert_eq!(prelude.output_frames, frames);
    let max = execution.max_target_positions;
    let required = crate::capacity::decode_schedule::greedy_self_kv_positions(
        1,
        decode_generated_token_step_cap(max, 1).unwrap(),
    )
    .unwrap();
    let axis = |logical_positions, resident_positions, hard_position_cap| {
        crate::models::seq2seq_decoder_state::Seq2SeqStateAxis {
            logical_positions,
            resident_positions,
            hard_position_cap,
        }
    };
    let cross = persistent_cross_attention_layer_stride_frames(frames);
    let state = |resident| Seq2SeqDecoderState {
        self_attention: axis(required, resident, max),
        cross_attention: axis(frames, cross, cross),
    };
    let mut tensors = WhisperDecoderExecutionTensorCache::default();
    let config = GgmlCpuGraphConfig::default();
    let mut runner = GgmlCpuGraphRunner::new(config).unwrap();
    let cache = WhisperDecoderPersistentWeightCache::build_static_stage(
        &mut runner,
        &plan,
        &weights.tensor_source,
        &mut tensors,
        max,
        &proof,
    )
    .unwrap();
    let mut session = WhisperDecoderPersistentStaticSession {
        reuse: None,
        reuse_config: None,
        cache,
        runner,
        graph_config: config,
        loaded_f16_weight_mode: WhisperLoadedF16WeightMode::ArenaCopy,
        plan,
        resident_capacity: state(max).resident_capacity(),
        decoder_state: state(max),
    };
    assert!(required < max);
    for request in [state(max), state(required), state(max)] {
        assert!(decoder_persistent_session_matches_runtime(
            &session,
            &execution,
            &prelude,
            1,
            request,
            config,
            WhisperLoadedF16WeightMode::ArenaCopy,
        ));
        session.decoder_state = request;
    }
}

#[test]
fn public_dispatch_rejects_invalid_whisper_input_and_pack() {
    use crate::models::ggml_asr_executor::{
        GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrDecoderStatePlanningInput,
        GgmlAsrExecutionDispatch, GgmlAsrExecutionError, GgmlAsrExecutionRequest,
        GgmlAsrPreparedAudio,
    };
    use crate::models::native_execution_services::{
        test_native_execution_services, with_test_cpu_candidate,
    };
    use crate::models::runtime_preflight::verified_pack_from_preflight_for_test;

    let temp = tempfile::tempdir().unwrap();
    let make_spec = || {
        TinyGgufFixtureSpec::whisper_oasr_v1_graph_ready_for_tokenizer_fail_closed(
            "whisper-fixture",
        )
        .with_whisper_minimal_tokenizer()
    };
    let valid = temp.path().join("valid.gguf");
    write_tiny_gguf_runtime_source(&valid, &make_spec()).unwrap();
    let valid_proof =
        crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&valid).unwrap();
    let options = GgmlAsrExecutionOptions::default();
    let audio = GgmlAsrPreparedAudio::mono_16khz(vec![0.0; 16_000]);
    let input = GgmlAsrDecoderStatePlanningInput::for_offline_request(
        &valid_proof,
        &audio,
        &options,
        GgmlCpuGraphBackend::Cpu,
    )
    .unwrap();
    let plan = super::super::capacity::plan_whisper_decoder_state(&input).unwrap();
    let state = GgmlAsrDecoderState::planned_for_test(plan, input.envelope);
    let services = test_native_execution_services();
    let dispatch = GgmlAsrExecutionDispatch::default().with_view_executor_for_adapter(
        WHISPER_GGML_ADAPTER_ID,
        Arc::new(WhisperGgmlExecutor::default()),
    );
    let arch = crate::arch::WHISPER_GGML_ARCHITECTURE_ID;
    let mut cases = Vec::new();
    let mut missing = make_spec();
    missing.metadata.remove("whisper.encoder.block_count");
    cases.push(("missing", missing, audio.clone(), "metadata"));
    cases.push((
        "shape",
        make_spec().with_tensor_shape("model.encoder.conv1.weight", [3, 3, 8]),
        audio.clone(),
        "shape",
    ));
    cases.push((
        "type",
        make_spec().with_tensor_type(
            "model.encoder.conv1.bias",
            26, // GGML_TYPE_I32
        ),
        audio.clone(),
        "type",
    ));
    let mut bad_rate = audio.clone();
    bad_rate.sample_rate_hz = 8_000;
    cases.push(("rate", make_spec(), bad_rate, "sample_rate"));
    let mut nan = audio;
    nan.samples_f32[0] = f32::NAN;
    cases.push(("nan", make_spec(), nan, "finite"));
    for (name, spec, audio, expected) in cases {
        let path = temp.path().join(format!("{name}.gguf"));
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let proof =
            crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&path).unwrap();
        let request = GgmlAsrExecutionRequest {
            execution_services: Arc::clone(&services),
            decoder_state: state.clone(),
            verified_pack: verified_pack_from_preflight_for_test(proof, arch),
            selected_family: crate::arch::builtin_adapter_descriptor(arch),
            prepared_audio: audio,
            request_options: options.clone(),
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                Some(RequestBackendPreference::CpuOnly),
                crate::ggml_runtime::AutoGpuPolicy::AllBackends,
            ),
            execution_context: Arc::new(crate::RequestExecutionContext::uncancellable("fixture")),
        };
        let error = with_test_cpu_candidate(&services, &request.verified_pack, || {
            dispatch.execute(&request)
        })
        .expect_err(&format!("{name} must be rejected"));
        assert!(
            matches!(error, GgmlAsrExecutionError::ExecutorFailed { .. }),
            "{name}: {error}"
        );
        assert!(
            error.to_string().to_lowercase().contains(expected),
            "{name}: {error}"
        );
    }
}

#[test]
fn public_dispatch_reuses_decoder_arena_for_large_small_large() {
    use crate::models::ggml_asr_executor::{
        GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrDecoderStatePlanningInput,
        GgmlAsrExecutionDispatch, GgmlAsrExecutionRequest, GgmlAsrPreparedAudio,
    };
    use crate::models::native_execution_services::{
        test_native_execution_services, with_test_cpu_candidate,
    };
    use crate::models::runtime_preflight::verified_pack_from_preflight_for_test;
    use std::collections::BTreeSet;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("whisper.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_graph_ready_for_tokenizer_fail_closed(
        "whisper-fixture",
    )
    .with_whisper_minimal_tokenizer();
    write_tiny_gguf_runtime_source(&path, &spec).unwrap();
    let models = dir.path().join("models");
    let sealed = crate::content_store::admit_file(&path, &models, |_| Ok(()))
        .unwrap()
        .object_path;
    crate::test_process_env::with_test_process_env(
        [
            ("OPENASR_HOME", Some(dir.path().into())),
            ("OPENASR_MODELS_DIR", Some(models.into_os_string())),
        ],
        || {
            let proof = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&sealed)
                .unwrap();
            let services = test_native_execution_services();
            let receipts = services.runtime_receipts();
            let arena_owner = receipts
                .host_neutral_owner_descriptor(
                    "system-memory-owner",
                    None,
                    Some("ggml.static-tensor-arena-context"),
                )
                .unwrap();
            let dispatch = GgmlAsrExecutionDispatch::default().with_view_executor_for_adapter(
                WHISPER_GGML_ADAPTER_ID,
                Arc::new(WhisperGgmlExecutor::default()),
            );
            let audio = GgmlAsrPreparedAudio::mono_16khz(vec![0.0; 16_000]);
            let mut ids = Vec::new();
            let mut capacities = Vec::new();
            for is_large in [true, false, true] {
                let options = GgmlAsrExecutionOptions {
                    prompt_token_ids: is_large.then(|| vec![1; 64]),
                    ..Default::default()
                };
                let planning = GgmlAsrDecoderStatePlanningInput::for_offline_request(
                    &proof,
                    &audio,
                    &options,
                    GgmlCpuGraphBackend::Cpu,
                )
                .unwrap();
                let plan = super::super::capacity::plan_whisper_decoder_state(&planning).unwrap();
                let state = GgmlAsrDecoderState::planned_for_test(plan, planning.envelope);
                capacities.push(
                    Seq2SeqDecoderState::from_request_state(
                        &state,
                        super::super::capacity::WHISPER_DECODER_STATE_IDS,
                    )
                    .unwrap()
                    .self_attention
                    .resident_positions,
                );
                let arch = crate::arch::WHISPER_GGML_ARCHITECTURE_ID;
                let request = GgmlAsrExecutionRequest {
                    execution_services: Arc::clone(&services),
                    decoder_state: state,
                    verified_pack: verified_pack_from_preflight_for_test(proof.clone(), arch),
                    selected_family: crate::arch::builtin_adapter_descriptor(arch),
                    prepared_audio: audio.clone(),
                    request_options: options,
                    backend_preference: GgmlAsrBackendPreference::CpuOnly,
                    resolved_runtime: crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
                        Some(RequestBackendPreference::CpuOnly),
                        crate::ggml_runtime::AutoGpuPolicy::AllBackends,
                    ),
                    execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                        "fixture",
                    )),
                };
                with_test_cpu_candidate(&services, &request.verified_pack, || {
                    dispatch.execute(&request)
                })
                .unwrap();
                let snapshot = receipts.snapshot();
                assert!(snapshot.completeness.live_state_complete);
                ids.push(
                    snapshot
                        .live_owners
                        .iter()
                        .filter(|owner| owner.descriptor == arena_owner)
                        .map(|owner| owner.id)
                        .collect::<BTreeSet<_>>(),
                );
            }
            assert!(capacities[0] > capacities[1], "{capacities:?}");
            assert_eq!(capacities[0], capacities[2]);
            assert!(
                ids[0].len() >= 3,
                "expected encoder, prelude and decoder arenas: {:?}",
                ids[0]
            );
            assert_eq!(ids[0], ids[1], "small request replaced a persistent arena");
            assert_eq!(ids[0], ids[2], "large request replaced a persistent arena");
        },
    );
}

#[test]
fn decode_generated_token_step_cap_is_bounded() {
    let cap =
        decode_generated_token_step_cap(448, 4).expect("cap should be derived from ctx budget");
    assert_eq!(cap, super::super::capacity::WHISPER_MAX_GENERATED_TOKENS);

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

    // Diarization-forced anchors share the plain path. Explicit word timestamps
    // collect cross-attention and therefore disable cross flash attention.
    assert_eq!(
        whisper_decoder_cross_attention_flags(&diarize_forced),
        whisper_decoder_cross_attention_flags(&plain)
    );
    assert_eq!(
        whisper_decoder_cross_attention_flags(&user_requested),
        (false, true)
    );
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
