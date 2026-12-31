use std::path::PathBuf;

use super::*;
use crate::TranscriptionControl;
use crate::ggml_runtime::{AutoGpuPolicy, RequestBackendPreference};
use crate::models::ggml_asr_executor::{
    GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrPreparedAudioView,
};
use crate::models::native_execution_services::{
    test_native_execution_services, with_test_cpu_candidate,
};
use crate::models::runtime_preflight::verified_pack_from_preflight_for_test;

#[test]
fn canceled_owner_recovers_and_keeps_both_stages_on_one_thread() {
    let dir = tempfile::tempdir().unwrap();
    let pack = dir.path().join("nano.oasr");
    let spec =
        crate::testing::TinyGgufFixtureSpec::funasr_nano_oasr_v1_runtime_ready("funasr-nano")
            .with_metadata("tokenizer.ggml.model", "gpt2")
            .with_string_array_metadata("tokenizer.ggml.tokens", (0..32).map(|i| format!("t{i}")))
            .with_string_array_metadata("tokenizer.ggml.merges", ["t 1"]);
    crate::testing::write_tiny_gguf_runtime_source(&pack, &spec).unwrap();
    let proof = crate::ggml_runtime::load_runtime_source_metadata_and_tensor_index(&pack).unwrap();
    let arch = crate::arch::FUNASR_NANO_GGML_ARCHITECTURE_ID;
    let services = test_native_execution_services();
    let executor = FunasrNanoGgmlExecutor::default();
    for release in [false, true] {
        let request = |control| GgmlAsrExecutionViewRequest {
            execution_services: Arc::clone(&services),
            decoder_state: GgmlAsrDecoderState::NoPersistentState,
            verified_pack: verified_pack_from_preflight_for_test(proof.clone(), arch),
            selected_family: crate::arch::builtin_adapter_descriptor(arch),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(Vec::new()),
            request_options: Default::default(),
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime: ResolvedFamilyRuntimeInput::resolve(
                Some(RequestBackendPreference::CpuOnly),
                AutoGpuPolicy::AllBackends,
            )
            .for_serial_cpu_resident_kv(),
            execution_context: Arc::new(crate::RequestExecutionContext::new(None, control)),
        };
        let run = |request: &GgmlAsrExecutionViewRequest<'_>, cancel_after_encode| {
            let stages = NanoStages::parse(request).unwrap();
            let cpu = GgmlCpuGraphBackend::Cpu;
            let control = Arc::clone(&request.execution_context.control);
            with_test_cpu_candidate(&services, &request.verified_pack, || {
                executor.0.execute(
                    request,
                    stages,
                    Some([sanm_graph_config(cpu), qwen_decoder_graph_config(cpu)]),
                    release,
                    || Ok(()),
                    move |(encoder, adapter), ()| {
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
            run(&request(Arc::new(TranscriptionControl::new())), true),
            Err(FunasrNanoExecutorError::Ownership(SessionError::PoolFailure { reason }))
                if reason == "transcription canceled"
        ));
        let first = run(&request(Arc::new(TranscriptionControl::new())), false).unwrap();
        let second = run(&request(Arc::new(TranscriptionControl::new())), false).unwrap();
        assert_ne!(first, second, "an unsealed pack must not return to idle");
    }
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
    let tokenizer = NanoStages::load_model(&proof).unwrap();
    let mut decoder = stages.build_decoder(&proof).unwrap();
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
        let (mut encoder, mut adapter) = stages.build_encoder(&proof).unwrap();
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
        let prompt = build_funasr_nano_decode_prompt(&tokenizer, tokens).unwrap();
        let positions = prompt.token_ids.len() + FUNASR_NANO_MAX_GENERATED_TOKENS;
        let result = decode_with_decoder(
            &mut decoder,
            stages.decoder.vocab_size,
            prompt,
            rows,
            &tokenizer,
            LlmKvCacheCapacity::new(positions, positions).unwrap(),
            &control,
            None,
            None,
        )
        .unwrap();
        assert_eq!(result.text.trim(), expected);
    }
}
