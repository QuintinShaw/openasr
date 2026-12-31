//! X-ASR Zipformer transducer runtime: fbank -> cache-aware encoder chunks ->
//! stateless RNN-T greedy decode.

#[cfg(test)]
use std::path::Path;

use std::sync::Arc;

#[cfg(test)]
use crate::PhraseBiasConfig;
use crate::api::backend::{Transcription, WordTimestamp};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgufRuntimeSourcePreflight,
    ResolvedFamilyRuntimeInput, build_runtime_tensor_reader_from_preflight,
};
#[cfg(test)]
use crate::ggml_runtime::{GgufMetadata, GgufTensorDataReader};
use crate::models::frame_sync_streaming_driver::FrameSyncStreamingTranscriptDriver;
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor,
};
use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptSession;
use crate::models::model_executor::{ModelExecutor, ModelSession, ModelStages, SourceBinding};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionError, SessionPoolLimits, SessionRequest,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::{NativeAsrSession, TranscriptionControl};

use super::frontend::{XASR_FINAL_FLUSH_TAIL_PAD_SAMPLES, XASR_SAMPLE_RATE_HZ};
use super::graph_config::{
    xasr_zipformer_encoder_graph_config, xasr_zipformer_speculative_blank_batch,
};
use super::runtime::{
    XasrCpuWeights, XasrHeadPlan, XasrZipformerPreparedRuntime, xasr_runtime_system_memory_quote,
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
    let mut runtime = XasrZipformerPreparedRuntime::from_reader_metadata_with_graph_config(
        reader,
        gguf_metadata,
        xasr_zipformer_encoder_graph_config(backend),
        XasrHeadPlan::for_request(backend, xasr_zipformer_speculative_blank_batch(backend)),
    )?;
    let features = XasrZipformerPreparedRuntime::prepare_features(samples)?;
    let result = runtime
        .transcribe_features(&features, &|| false, None)
        .map_err(|e| e.to_string())?;
    transcription_from_decode(
        &runtime,
        result,
        word_timestamps,
        pcm_duration_seconds(samples),
    )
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

#[derive(Debug, thiserror::Error)]
pub(super) enum XasrError {
    #[error("{0}")]
    Runtime(String),
    #[error(transparent)]
    Session(#[from] SessionError),
}

impl From<String> for XasrError {
    fn from(reason: String) -> Self {
        Self::Runtime(reason)
    }
}

pub(super) struct XasrStages {
    config: GgmlCpuGraphConfig,
    head: XasrHeadPlan,
}

pub(super) type XasrRuntimeSession = ModelSession<XasrStages>;

impl XasrStages {
    fn new(resolved: ResolvedFamilyRuntimeInput) -> Self {
        let backend = resolved.backend();
        Self {
            config: xasr_zipformer_encoder_graph_config(backend),
            head: XasrHeadPlan::for_request(
                backend,
                xasr_zipformer_speculative_blank_batch(backend),
            ),
        }
    }

    fn cpu(&self, resolved: ResolvedFamilyRuntimeInput) -> Option<[GgmlCpuGraphConfig; 2]> {
        SessionRequest::cpu_stages(
            resolved.backend(),
            self.config,
            self.config,
            resolved.reuse_mode(),
        )
    }
}

pub(super) struct XasrModel {
    _binding: SourceBinding,
    cpu: Option<XasrCpuWeights>,
}

impl HostNeutralPreparedRuntime for LoadedModel<XasrModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let binding = Self::binding_bytes(context.metadata, context.tensor_index, id)
            .map_err(|e| SystemMemoryOwnerError::capacity_failure("xasr binding", e))?;
        let weights = if context.backend == GgmlCpuGraphBackend::Cpu {
            Some(xasr_runtime_system_memory_quote(
                context.metadata,
                context.tensor_index,
                id,
                XasrHeadPlan::Host,
            )?)
        } else {
            None
        };
        let add = |bytes: u64| {
            binding.checked_add(bytes).ok_or_else(|| {
                SystemMemoryOwnerError::capacity_failure(
                    "xasr model",
                    "model byte count overflowed",
                )
            })
        };
        SystemMemoryAllocationQuote::new(
            format!("xasr-model:{id}"),
            add(weights.as_ref().map_or(0, |w| w.peak_bytes))?,
            add(weights.as_ref().map_or(0, |w| w.retained_bytes))?,
        )
    }
}

impl SystemMemoryMaterialization for LoadedModel<XasrModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = &self.preflight;
        Self::binding_bytes(
            proof.metadata(),
            proof.tensor_index(),
            proof.runtime_source().content_id(),
        )?
        .checked_add(
            self.weights
                .cpu
                .as_ref()
                .map_or(0, |w| w.retained_system_memory_bytes),
        )
        .ok_or_else(|| "xasr model byte count overflowed".to_string())
    }
}

impl ModelStages for XasrStages {
    type ModelData = XasrModel;
    type Encoder = XasrZipformerPreparedRuntime;
    type Decoder = ();
    type Error = XasrError;

    fn max_sessions(&self) -> usize {
        if self.config.backend == GgmlCpuGraphBackend::Cpu {
            2
        } else {
            4
        }
    }

    fn graph_variant(&self) -> u8 {
        match self.head {
            XasrHeadPlan::Host => 0,
            XasrHeadPlan::Graph {
                speculative_blank_batch,
            } => 1 + u8::from(speculative_blank_batch),
        }
    }

    fn load_model(proof: &GgufRuntimeSourcePreflight) -> Result<XasrModel, XasrError> {
        Ok(XasrModel {
            _binding: SourceBinding::load(proof, "xasr-model")?,
            cpu: None,
        })
    }

    fn model_variant(&self) -> bool {
        self.config.backend == GgmlCpuGraphBackend::Cpu
    }

    fn load_model_for_stage(
        &self,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<XasrModel, XasrError> {
        let mut model = Self::load_model(proof)?;
        if self.model_variant() {
            model.cpu = Some(XasrCpuWeights::load(proof)?);
        }
        Ok(model)
    }

    fn build_encoder_with_model(
        &self,
        proof: &GgufRuntimeSourcePreflight,
        model: &XasrModel,
    ) -> Result<Self::Encoder, XasrError> {
        if let Some(weights) = &model.cpu {
            Ok(XasrZipformerPreparedRuntime::from_cpu_weights(
                weights,
                proof,
                self.config,
                self.head,
            )?)
        } else {
            self.build_encoder(proof)
        }
    }

    fn build_encoder(
        &self,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<Self::Encoder, XasrError> {
        let reader = build_runtime_tensor_reader_from_preflight(proof)
            .map_err(|e| XasrError::Runtime(e.to_string()))?;
        Ok(
            XasrZipformerPreparedRuntime::from_reader_metadata_with_graph_config(
                &reader,
                proof.metadata(),
                self.config,
                self.head,
            )?,
        )
    }

    fn encoder_quote(
        &self,
        proof: &GgufRuntimeSourcePreflight,
    ) -> Result<SystemMemoryAllocationQuote, XasrError> {
        if self.config.backend == GgmlCpuGraphBackend::Cpu {
            return SystemMemoryAllocationQuote::new("xasr-shared-cpu-session", 0, 0)
                .map_err(|e| XasrError::Runtime(e.to_string()));
        }
        xasr_runtime_system_memory_quote(
            proof.metadata(),
            proof.tensor_index(),
            proof.runtime_source().content_id(),
            self.head,
        )
        .map_err(|e| XasrError::Runtime(e.to_string()))
    }

    fn encoder_bytes(runtime: &Self::Encoder) -> Result<u64, String> {
        Ok(runtime.retained_system_memory_bytes)
    }

    fn build_decoder(&self, _: &GgufRuntimeSourcePreflight) -> Result<(), XasrError> {
        Ok(())
    }

    fn decoder_quote(
        &self,
        _: &GgufRuntimeSourcePreflight,
    ) -> Result<SystemMemoryAllocationQuote, XasrError> {
        SystemMemoryAllocationQuote::new("unit decoder", 0, 0)
            .map_err(|e| XasrError::Runtime(e.to_string()))
    }

    fn decoder_bytes(_: &()) -> Result<u64, String> {
        Ok(0)
    }
}

pub(crate) struct XasrZipformerGgmlExecutor {
    executor: ModelExecutor<XasrStages>,
}

impl Default for XasrZipformerGgmlExecutor {
    fn default() -> Self {
        let budget = crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self {
            executor: ModelExecutor::new(
                "openasr-xasr-runtime-owner",
                SessionPoolLimits::new(4, budget, 4),
            ),
        }
    }
}

impl XasrZipformerGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.executor.evict(pack_content_id);
    }

    pub(super) fn checkout_stream(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<XasrRuntimeSession, XasrError> {
        let resolved = request.resolved_runtime;
        let stages = XasrStages::new(resolved);
        let cpu = stages.cpu(resolved);
        self.executor.checkout(
            &request.verified_pack,
            resolved,
            stages,
            cpu,
            Arc::new(TranscriptionControl::detached()),
        )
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
        let resolved = request.resolved_runtime;
        let stages = XasrStages::new(resolved);
        let cpu = (resolved.backend() == GgmlCpuGraphBackend::Cpu).then_some([stages.config; 2]);
        let demand = cpu.is_some().then(CpuSessionDemand::preparing);
        let features =
            XasrZipformerPreparedRuntime::prepare_features(&request.prepared_audio.samples_f32)
                .map_err(fail)?;
        let duration = pcm_duration_seconds(&request.prepared_audio.samples_f32);
        let control = Arc::clone(&request.execution_context.control);
        let progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        let timestamps = request.request_options.word_timestamps;
        let session = self
            .executor
            .checkout_file(request, stages, cpu)
            .map_err(|e| fail(e.to_string()))?;
        drop(demand);
        let output = session
            .run_encoder(move |runtime, _| {
                let result = runtime
                    .transcribe_features(&features, &|| control.is_canceled(), progress.as_ref())
                    .map_err(|e| XasrError::Runtime(e.to_string()))?;
                Ok(transcription_from_decode(
                    runtime, result, timestamps, duration,
                )?)
            })
            .map_err(|e| fail(e.to_string()))?;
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
        self.executor.clear();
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

        let runtime = self
            .checkout_stream(request)
            .map_err(|e| fail(e.to_string()))?;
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
        self.executor.clear();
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
    #[ignore = "host-local: requires OPENASR_XASR_PACK"]
    fn xasr_word_timestamps_align_with_real_speech_when_pack_present() {
        let pack = crate::testing::external_test_fixture_path(
            "OPENASR_XASR_PACK",
            "X-ASR q8_0 runtime pack",
        )
        .expect("set OPENASR_XASR_PACK");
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
}
