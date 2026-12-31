use std::path::{Path, PathBuf};

use super::*;
use crate::TranscriptionControl;
use crate::ggml_runtime::{AutoGpuPolicy, RequestBackendPreference};
use crate::models::ggml_asr_executor::{
    GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrPreparedAudioView,
};
use crate::models::native_execution_services::{
    NativeExecutionServices, test_native_execution_services, with_test_cpu_candidate,
};
use crate::models::runtime_preflight::verified_pack_from_preflight_for_test;

fn write_fixture(path: &Path) {
    let spec =
        crate::testing::TinyGgufFixtureSpec::funasr_nano_oasr_v1_runtime_ready("funasr-nano")
            .with_metadata("tokenizer.ggml.model", "gpt2")
            .with_string_array_metadata("tokenizer.ggml.tokens", (0..32).map(|i| format!("t{i}")))
            .with_string_array_metadata("tokenizer.ggml.merges", ["t 1"]);
    crate::testing::write_tiny_gguf_runtime_source(path, &spec).unwrap();
}

fn cpu_request(
    services: &Arc<NativeExecutionServices>,
    proof: GgufRuntimeSourcePreflight,
) -> GgmlAsrExecutionViewRequest<'static> {
    let arch = crate::arch::FUNASR_NANO_GGML_ARCHITECTURE_ID;
    GgmlAsrExecutionViewRequest {
        execution_services: Arc::clone(services),
        decoder_state: GgmlAsrDecoderState::NoPersistentState,
        verified_pack: verified_pack_from_preflight_for_test(proof, arch),
        selected_family: crate::arch::builtin_adapter_descriptor(arch),
        prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(Vec::new()),
        request_options: Default::default(),
        backend_preference: GgmlAsrBackendPreference::CpuOnly,
        resolved_runtime: ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::CpuOnly),
            AutoGpuPolicy::AllBackends,
        ),
        execution_context: Arc::new(crate::RequestExecutionContext::new(
            None,
            Arc::new(TranscriptionControl::new()),
        )),
    }
}

#[test]
fn canceled_owner_recovers_and_keeps_both_stages_on_one_thread() {
    let dir = tempfile::tempdir().unwrap();
    let pack = dir.path().join("nano.oasr");
    write_fixture(&pack);
    let proof = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack).unwrap();
    let services = test_native_execution_services();
    let executor = FunasrNanoGgmlExecutor::default();
    let request = || {
        let mut request = cpu_request(&services, proof.clone());
        request.resolved_runtime = request.resolved_runtime.for_serial_cpu_resident_kv();
        request
    };
    for release in [false, true] {
        let run = |request: &GgmlAsrExecutionViewRequest<'_>, cancel_after_encode| {
            let stages = NanoStages::parse(request).unwrap();
            let cpu = GgmlCpuGraphBackend::Cpu;
            let control = Arc::clone(&request.execution_context.control);
            with_test_cpu_candidate(&services, &request.verified_pack, || {
                executor.0.execute(
                    request,
                    stages,
                    [sanm_graph_config(cpu), qwen_decoder_graph_config(cpu)],
                    release,
                    || Ok(()),
                    move |(encoder, adapter), _, ()| {
                        use crate::models::graph_runtime_config::request_inference_threads_override;
                        assert!(request_inference_threads_override().is_some_and(|n| n > 0));
                        assert!(encoder.shares_loaded_weights(adapter.loaded_weights()));
                        if cancel_after_encode {
                            control.request_cancel();
                        }
                        Ok(std::thread::current().id())
                    },
                    move |_, _, encoder_thread| {
                        assert!(
                            !cancel_after_encode,
                            "a canceled encoder must not reach decode"
                        );
                        assert_eq!(encoder_thread, std::thread::current().id());
                        Ok(encoder_thread)
                    },
                )
            })
        };
        assert!(matches!(
            run(&request(), true),
            Err(FunasrNanoExecutorError::Ownership(SessionError::PoolFailure { reason }))
                if reason == "transcription canceled"
        ));
        let first = run(&request(), false).unwrap();
        let second = run(&request(), false).unwrap();
        if release {
            assert_ne!(first, second, "split stages must not return to idle");
        } else {
            assert_eq!(first, second, "combined stages must return to idle");
        }
    }
}

#[cfg(unix)]
#[test]
fn sealed_fresh_graph_reuses_the_owner_but_rejects_a_replaced_mapping() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models");
    let direct = dir.path().join("nano.oasr");
    write_fixture(&direct);
    let object = crate::content_store::admit_file(&direct, &root, |_| Ok(()))
        .unwrap()
        .object_path;
    crate::test_process_env::with_test_process_env(
        [
            ("OPENASR_HOME", Some(dir.path().into())),
            ("OPENASR_MODELS_DIR", Some(root.into_os_string())),
        ],
        || {
            let services = test_native_execution_services();
            let proof = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&object)
                .unwrap();
            let request = cpu_request(&services, proof);
            let stages = NanoStages::parse(&request).unwrap();
            assert_eq!(
                stages.resolved.reuse_mode(),
                GgmlDecodeReuseMode::FreshGraph
            );
            let executor = FunasrNanoGgmlExecutor::default();
            let run = || {
                executor.0.execute(
                    &request,
                    stages,
                    ViewCpu::Live(None),
                    false,
                    || Ok(()),
                    |_, _, ()| Ok(std::thread::current().id()),
                    |_, _, id| Ok(id),
                )
            };
            let checkout =
                || with_test_cpu_candidate(&services, &request.verified_pack, run).unwrap();
            assert_eq!(
                checkout(),
                checkout(),
                "FreshGraph still reuses the sealed owner"
            );
            std::fs::rename(&object, object.with_extension("previous")).unwrap();
            std::fs::copy(&direct, &object).unwrap();
            crate::content_store::seal_object(&object).unwrap();
            assert!(matches!(
                run(),
                Err(FunasrNanoExecutorError::Ownership(
                    SessionError::PoolFailure { .. }
                ))
            ));
        },
    );
}

#[test]
#[ignore = "requires OPENASR_FUNASR_NANO_GOLDEN_DIR and OPENASR_FUNASR_NANO_PACK"]
fn golden_encoder_adapter_cosine_and_end_to_end_text() {
    let dir = PathBuf::from(std::env::var_os("OPENASR_FUNASR_NANO_GOLDEN_DIR").unwrap());
    let pack = PathBuf::from(std::env::var_os("OPENASR_FUNASR_NANO_PACK").unwrap());
    let read_f32 = |name| -> Vec<f32> {
        std::fs::read(dir.join(name))
            .unwrap()
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect()
    };
    let proof = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack).unwrap();
    let stages = NanoStages {
        encoder: parse_funasr_nano_encoder_metadata(proof.metadata()).unwrap(),
        adapter: parse_funasr_nano_adapter_metadata(proof.metadata()).unwrap(),
        decoder: parse_funasr_nano_decoder_metadata(proof.metadata()).unwrap(),
        resolved: ResolvedFamilyRuntimeInput::resolve(
            Some(RequestBackendPreference::CpuOnly),
            AutoGpuPolicy::AllBackends,
        ),
    };
    let model = LoadedModel {
        weights: NanoStages::load_model(&proof, stages.resolved.backend()).unwrap(),
        preflight: proof.clone(),
        _local_residency: None,
    };
    let mut decoder = stages.build_decoder(&model).unwrap();
    let control = Arc::new(TranscriptionControl::new());
    for (tag, expected) in [
        (
            "en",
            "The tribal chieftain called for the boy, and presented him with fifty pieces of gold.",
        ),
        ("zh", "开饭时间早上九点至下午五点。"),
    ] {
        let lfr = read_f32(format!("lfr_{tag}.bin"));
        let oracle = read_f32(format!("adp_{tag}.bin"));
        let input = build_sanm_encoder_input(
            &[],
            &lfr,
            stages.encoder.feature_dim,
            stages.encoder.d_model,
        )
        .unwrap();
        let (mut encoder, mut adapter) = stages.build_encoder(&model).unwrap();
        let out = encoder
            .encode(&input.data, input.n_frames, input.feature_dim)
            .unwrap();
        let (mut rows, frames) = adapter
            .run(&out.rows, out.frame_count, out.d_model)
            .unwrap();
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| *x as f64 * *y as f64)
                .sum::<f64>()
        };
        assert_eq!(rows.len(), oracle.len());
        assert!(dot(&rows, &oracle) / (dot(&rows, &rows) * dot(&oracle, &oracle)).sqrt() > 0.999);
        let tokens = funasr_nano_audio_token_count(out.frame_count).min(frames);
        rows.truncate(tokens * stages.adapter.llm_dim);
        let prompt = build_funasr_nano_decode_prompt(&model.weights, tokens).unwrap();
        let positions = prompt.token_ids.len() + FUNASR_NANO_MAX_GENERATED_TOKENS;
        let result = decode_with_decoder(
            &mut decoder,
            stages.decoder.vocab_size,
            prompt,
            rows,
            &model.weights,
            LlmKvCacheCapacity::new(positions, positions).unwrap(),
            &control,
            None,
            None,
        )
        .unwrap();
        assert_eq!(result.text.trim(), expected);
    }
}
