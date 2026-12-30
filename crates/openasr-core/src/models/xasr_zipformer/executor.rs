//! X-ASR Zipformer transducer runtime: fbank -> cache-aware encoder chunks ->
//! stateless RNN-T greedy decode.

#[cfg(test)]
use std::path::Path;

use crate::NativeAsrSession;
use crate::PhraseBiasConfig;
use crate::api::backend::{Transcription, WordTimestamp};
use crate::ggml_runtime::GgmlCpuGraphBackend;
use crate::ggml_runtime::GgufRuntimeSourcePreflight;
#[cfg(test)]
use crate::ggml_runtime::{GgufMetadata, GgufTensorDataReader};
use crate::models::frame_sync_streaming_driver::FrameSyncStreamingTranscriptDriver;
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor,
};
use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptSession;
use crate::models::native_execution_services::session::is_sealed_store_source;

use super::cpu_session::CpuSessions;
use super::frontend::{XASR_FINAL_FLUSH_TAIL_PAD_SAMPLES, XASR_SAMPLE_RATE_HZ};
use super::runtime::{
    XasrRuntimeActorPool, XasrZipformerPreparedRuntime, checkout_prepared_runtime,
    runtime_actor_pool,
};
use super::streaming_decoder::XasrIncrementalDecoder;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct XasrZipformerTranscription {
    pub text: String,
    pub words: Vec<WordTimestamp>,
}

pub(super) fn transcription_from_decode(
    runtime: &XasrZipformerPreparedRuntime,
    result: crate::models::xasr_zipformer::greedy::XasrGreedyDecodeResult,
    word_timestamps: bool,
    duration_seconds: f32,
) -> Result<XasrZipformerTranscription, String> {
    let words = if word_timestamps {
        // `encoder_frames` covers the tail-padded audio, so map frames against
        // the padded duration and clamp back into the real clip: words inside
        // real speech keep their true times, and a token emitted in the pad
        // region (terminal punctuation) lands at the audio end.
        let padded_duration_seconds = if duration_seconds > 0.0 {
            duration_seconds + XASR_FINAL_FLUSH_TAIL_PAD_SAMPLES as f32 / XASR_SAMPLE_RATE_HZ as f32
        } else {
            duration_seconds
        };
        let mut words = runtime.tokenizer().word_timestamps_from_emission_frames(
            &result.token_ids,
            &result.emit_frames,
            &result.emit_probabilities,
            result.encoder_frames,
            padded_duration_seconds,
        )?;
        for word in &mut words {
            word.start = word.start.min(duration_seconds);
            word.end = word.end.min(duration_seconds);
        }
        words
    } else {
        Vec::new()
    };
    Ok(XasrZipformerTranscription {
        text: result.text,
        words,
    })
}

#[cfg(test)]
pub(crate) fn transcribe_xasr_zipformer_pcm(
    reader: &GgufTensorDataReader,
    gguf_metadata: &GgufMetadata,
    samples: &[f32],
    phrase_bias: Option<&PhraseBiasConfig>,
    word_timestamps: bool,
    backend: GgmlCpuGraphBackend,
) -> Result<XasrZipformerTranscription, String> {
    if phrase_bias.is_some() {
        return Err("xasr-zipformer phrase bias is not supported".to_string());
    }
    let mut runtime =
        XasrZipformerPreparedRuntime::from_reader_metadata(reader, gguf_metadata, backend)?;
    let result = runtime.transcribe(samples, &|| false, None)?;
    transcription_from_decode(
        &runtime,
        result,
        word_timestamps,
        pcm_duration_seconds(samples),
    )
}

fn transcribe_xasr_zipformer_pcm_cached(
    runtime_pool: &XasrRuntimeActorPool,
    samples: &[f32],
    preflight: &GgufRuntimeSourcePreflight,
    phrase_bias: Option<&PhraseBiasConfig>,
    word_timestamps: bool,
    backend: GgmlCpuGraphBackend,
    execution_lane: &crate::models::native_execution_services::ExecutionLaneKey,
    control: std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
) -> Result<XasrZipformerTranscription, String> {
    if phrase_bias.is_some() {
        return Err("xasr-zipformer phrase bias is not supported".to_string());
    }
    let actor = checkout_prepared_runtime(runtime_pool, preflight, backend, execution_lane)?;
    let samples = samples.to_vec();
    actor
        .call_mut(move |runtime| {
            let result = runtime.transcribe(
                &samples,
                &|| control.is_canceled(),
                decode_work_progress.as_ref(),
            )?;
            transcription_from_decode(
                runtime,
                result,
                word_timestamps,
                pcm_duration_seconds(&samples),
            )
        })
        .map_err(|error| error.to_string())?
}

pub(super) fn pcm_duration_seconds(samples: &[f32]) -> f32 {
    samples.len() as f32 / 16_000.0_f32
}

fn reject_xasr_phrase_bias(
    selected_family: &crate::GgmlFamilyAdapterDescriptor,
) -> Result<(), GgmlAsrExecutionError> {
    Err(GgmlAsrExecutionError::PhraseBiasUnsupported {
        adapter_id: selected_family.adapter_id,
        model_family: selected_family.model_family,
    })
}

#[derive(Debug)]
pub(crate) struct XasrZipformerGgmlExecutor {
    cpu_sessions: CpuSessions,
    runtime_pool: XasrRuntimeActorPool,
    // Legacy graph owners retain native file-backed tensor views even on GPU.
    // A loose file may live for one request/stream, but never return idle.
    transient_pool: XasrRuntimeActorPool,
}

impl Default for XasrZipformerGgmlExecutor {
    fn default() -> Self {
        Self {
            cpu_sessions: CpuSessions::default(),
            runtime_pool: runtime_actor_pool(true),
            transient_pool: runtime_actor_pool(false),
        }
    }
}

impl XasrZipformerGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.cpu_sessions.invalidate(Some(pack_content_id));
        for pool in [&self.runtime_pool, &self.transient_pool] {
            pool.evict_where(|(key, ..)| key.pack_content_id == pack_content_id);
        }
    }

    #[cfg(test)]
    pub(super) fn cpu_sessions(&self) -> &CpuSessions {
        &self.cpu_sessions
    }

    fn legacy_pool(&self, sealed: bool) -> &XasrRuntimeActorPool {
        if sealed {
            &self.runtime_pool
        } else {
            &self.transient_pool
        }
    }

    fn clear_idle_state(&self) {
        self.cpu_sessions.invalidate(None);
        self.runtime_pool.clear();
        self.transient_pool.clear();
    }
}

impl GgmlAsrViewExecutor for XasrZipformerGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        XasrZipformerGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        crate::arch::XASR_ZIPFORMER_EXECUTOR_COMPONENT_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        false
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        if request
            .request_options
            .phrase_bias
            .as_ref()
            .is_some_and(|phrase_bias| !phrase_bias.is_empty())
        {
            reject_xasr_phrase_bias(&request.selected_family)?;
        }
        let fail = |reason: String| {
            GgmlAsrExecutionError::executor_failed(
                crate::arch::XASR_ZIPFORMER_EXECUTOR_COMPONENT_ID,
                request.selected_family.adapter_id,
                reason,
            )
        };
        let preflight = request.runtime_source_preflight();
        let execution_lane = request
            .execution_context
            .native_execution_lane()
            .ok_or_else(|| {
                fail("xasr request is missing its candidate-resolved execution lane".to_string())
            })?;
        let (sealed, ticket) = self
            .cpu_sessions
            .qualify(preflight.runtime_source())
            .map_err(fail)?;
        let output = if let Some(output) = self
            .cpu_sessions
            .transcribe(request, execution_lane, sealed, &ticket)
            .map_err(fail)?
        {
            output
        } else {
            transcribe_xasr_zipformer_pcm_cached(
                self.legacy_pool(sealed),
                &request.prepared_audio.samples_f32,
                preflight,
                request.request_options.phrase_bias.as_ref(),
                request.request_options.word_timestamps,
                request.resolved_runtime.backend(),
                execution_lane,
                std::sync::Arc::clone(&request.execution_context.control),
                request
                    .execution_context
                    .decode_work_progress_observer()
                    .cloned(),
            )
            .map_err(fail)?
        };
        let duration = pcm_duration_seconds(&request.prepared_audio.samples_f32);
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::segment_if_nonempty(
                output.text,
                duration,
                output.words,
                None,
            ),
            carry_context: None,
            decode_truncation: None,
        })
    }

    fn unload_idle_state(&self) {
        self.clear_idle_state();
    }
}

impl GgmlAsrStreamingExecutor for XasrZipformerGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        crate::arch::XASR_ZIPFORMER_STREAMING_EXECUTOR_COMPONENT_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        let fail = |reason: String| {
            GgmlAsrExecutionError::executor_failed(
                crate::arch::XASR_ZIPFORMER_STREAMING_EXECUTOR_COMPONENT_ID,
                request.selected_family.adapter_id,
                reason,
            )
        };
        if request.selected_family.adapter_id != crate::XASR_ZIPFORMER_GGML_ADAPTER_ID {
            return Err(fail(format!(
                "xasr-zipformer streaming executor requires adapter '{}', got '{}'",
                crate::XASR_ZIPFORMER_GGML_ADAPTER_ID,
                request.selected_family.adapter_id
            )));
        }
        if request
            .request_options
            .phrase_bias
            .as_ref()
            .is_some_and(|phrase_bias| !phrase_bias.is_empty())
        {
            reject_xasr_phrase_bias(&request.selected_family)?;
        }

        let preflight = request.runtime_source_preflight();
        let runtime = checkout_prepared_runtime(
            self.legacy_pool(is_sealed_store_source(preflight.runtime_source())),
            preflight,
            request.resolved_runtime.backend(),
            &request.execution_lane,
        )
        .map_err(fail)?;
        let session_suffix = &request.session_context.session_id.0;
        let decoder = XasrIncrementalDecoder::new(
            request,
            crate::arch::XASR_ZIPFORMER_STREAMING_EXECUTOR_COMPONENT_ID,
            crate::XASR_ZIPFORMER_GGML_ADAPTER_ID,
            runtime,
        )?;
        let driver = FrameSyncStreamingTranscriptDriver::new(
            crate::arch::XASR_ZIPFORMER_STREAMING_EXECUTOR_COMPONENT_ID,
            crate::XASR_ZIPFORMER_GGML_ADAPTER_ID,
            format!("utt_{session_suffix}"),
            format!("seg_{session_suffix}"),
            1,
            decoder,
        );
        let session = GgmlAsrStreamingTranscriptSession::new(
            crate::arch::XASR_ZIPFORMER_STREAMING_EXECUTOR_COMPONENT_ID,
            request,
            driver,
        )?;
        Ok(Box::new(session))
    }

    fn unload_idle_state(&self) {
        self.clear_idle_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::read_gguf_metadata;

    #[test]
    fn missing_pack_fails_before_executor_work() {
        // `load` now takes an already-validated `GgmlRuntimeSource`; a
        // missing pack must fail closed at that earlier validation step
        // (never inside `load` itself, which no longer touches a bare path).
        let error = crate::validate_ggml_runtime_source_path(Path::new("/tmp/missing-xasr.oasr"))
            .expect_err("missing pack should fail");
        assert!(!error.to_string().trim().is_empty());
    }

    #[test]
    #[ignore = "host-local: requires the X-ASR q8_0 pack under tmp/xasr-test/out"]
    fn xasr_word_timestamps_align_with_real_speech_when_pack_present() {
        let pack = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/xasr-test/out/xasr-zh-en-onnx-q8_0.oasr");
        if !pack.exists() {
            eprintln!("skipping: xasr q8_0 pack absent at {}", pack.display());
            return;
        }
        let wav = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/jfk.wav")
            .canonicalize()
            .expect("sample wav fixture path must exist");
        let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            wav,
            "xasr word timestamp test",
            "xasr word timestamp test",
        )
        .expect("sample wav should load");
        let duration_seconds = samples.len() as f32 / 16_000.0;
        let reader = GgufTensorDataReader::from_path(&pack).expect("reader");
        let metadata = read_gguf_metadata(&pack).expect("metadata");
        let output = transcribe_xasr_zipformer_pcm(
            &reader,
            &metadata,
            &samples,
            None,
            true,
            GgmlCpuGraphBackend::Cpu,
        )
        .expect("xasr word timestamps");

        assert!(!output.words.is_empty(), "real speech must yield words");
        let mut previous_start = 0.0_f32;
        for word in &output.words {
            assert!(word.start >= previous_start, "starts must be monotonic");
            assert!(word.end >= word.start);
            assert!(word.end <= duration_seconds + 0.05);
            previous_start = word.start;
            // The transducer path captures a joiner softmax probability for
            // every emission, so every word must carry a sane confidence.
            let confidence = word
                .confidence
                .expect("xasr words must carry confidence from emission probabilities");
            assert!((0.0..=1.0).contains(&confidence), "confidence {confidence}");
        }
        // The words are exactly the non-special decoded pieces, so modulo
        // whitespace they must reproduce the transcript.
        let joined = output
            .words
            .iter()
            .map(|word| word.word.as_str())
            .collect::<String>();
        let despace = |text: &str| {
            text.chars()
                .filter(|ch| !ch.is_whitespace())
                .collect::<String>()
        };
        assert_eq!(despace(&joined), despace(&output.text));
    }

    #[test]
    #[ignore = "host-local: runs X-ASR executor on the local ONNX-derived pack and synthetic audio"]
    fn xasr_zipformer_executor_smoke_when_pack_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp/xasr-test/out");
        let pack = root.join("xasr-zh-en-onnx-fp16.oasr");
        if !pack.exists() {
            eprintln!("skipping: xasr fp16 pack absent at {}", pack.display());
            return;
        }
        let reader = GgufTensorDataReader::from_path(&pack).expect("reader");
        let metadata = read_gguf_metadata(&pack).expect("metadata");
        let samples = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.05)
            .collect::<Vec<_>>();
        let output = transcribe_xasr_zipformer_pcm(
            &reader,
            &metadata,
            &samples,
            None,
            true,
            GgmlCpuGraphBackend::Cpu,
        )
        .expect("xasr executor smoke");
        assert!(output.text.is_char_boundary(output.text.len()));
    }
}
