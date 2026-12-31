//! File and live audio use the same RNNT stream implementation.
//! Predictor state and acoustic history are always local to an utterance.

use std::sync::Arc;

use crate::api::backend::{Transcription, WordTimestamp};
use crate::arch::{
    NEMOTRON_STREAMING_EXECUTOR_COMPONENT_ID as FILE,
    NEMOTRON_STREAMING_GGML_ADAPTER_ID as ADAPTER,
    NEMOTRON_STREAMING_SESSION_COMPONENT_ID as SESSION,
};
use crate::device::pack_weight_residency::PackWeightResidencyHandle;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphConfig, GgufRuntimeSourcePreflight, ResolvedFamilyRuntimeInput,
};
use crate::models::frame_sync_streaming_driver::FrameSyncStreamingTranscriptDriver;
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderStateContract, GgmlAsrExecutionError, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    GgmlAsrViewExecutor,
};
use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptSession;
use crate::models::model_executor::{ModelExecutor, ModelSession, ModelStages};
use crate::models::native_execution_services::session::{
    CpuSessionDemand, LoadedModel, SessionError, SessionPoolLimits, SessionRequest,
    acquire_sealed_pack_weight_residency, is_sealed_store_source,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::sentencepiece_word_timestamps::{
    TimedSentencePieceToken, assemble_sentencepiece_word_timestamps,
};
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::{NativeAsrSession, TranscriptionControl};

use super::runtime::{Runtime, Stream};
use super::streaming_decoder::IncrementalDecoder;
use super::tokenizer;

pub(super) type RuntimeSession = ModelSession<NemotronStages>;

#[derive(Debug, thiserror::Error)]
pub(super) enum NemotronError {
    #[error("{0}")]
    Runtime(String),
    #[error(transparent)]
    Session(#[from] SessionError),
}

impl From<String> for NemotronError {
    fn from(reason: String) -> Self {
        Self::Runtime(reason)
    }
}

pub(super) struct NemotronModel {
    _residency: Option<PackWeightResidencyHandle>,
}

impl HostNeutralPreparedRuntime for LoadedModel<NemotronModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let bytes =
            Self::binding_bytes(context.metadata, context.tensor_index, id).map_err(|reason| {
                SystemMemoryOwnerError::capacity_failure("nemotron binding", reason)
            })?;
        SystemMemoryAllocationQuote::new(format!("nemotron-binding:{id}"), bytes, bytes)
    }
}

impl SystemMemoryMaterialization for LoadedModel<NemotronModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = &self.preflight;
        Self::binding_bytes(
            proof.metadata(),
            proof.tensor_index(),
            proof.runtime_source().content_id(),
        )
    }
}

pub(super) struct NemotronStages(GgmlCpuGraphBackend);

impl ModelStages for NemotronStages {
    type ModelData = NemotronModel;
    type Encoder = Runtime;
    type Decoder = ();
    type Error = NemotronError;

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        let source = proof.runtime_source();
        let _residency = is_sealed_store_source(source)
            .then(|| acquire_sealed_pack_weight_residency(source, "nemotron_streaming_residency"))
            .transpose()?;
        Ok(NemotronModel { _residency })
    }

    fn build_encoder(&self, model: &LoadedModel<Self::ModelData>) -> Result<Runtime, Self::Error> {
        let proof = &model.preflight;
        Ok(Runtime::new(proof, self.0, None)?)
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        Ok(Runtime::memory_quote(proof)?)
    }

    fn encoder_bytes(runtime: &Runtime) -> Result<u64, String> {
        runtime.retained_system_memory_bytes()
    }

    fn build_decoder(&self, _: &LoadedModel<Self::ModelData>) -> Result<(), Self::Error> {
        Ok(())
    }

    fn decoder_quote(
        &self,
        _: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        SystemMemoryAllocationQuote::new("unit decoder", 0, 0)
            .map_err(|err| NemotronError::Runtime(err.to_string()))
    }

    fn decoder_bytes(_: &()) -> Result<u64, String> {
        Ok(0)
    }
}

pub(crate) struct NemotronStreamingGgmlExecutor {
    executor: ModelExecutor<NemotronStages>,
}

impl Default for NemotronStreamingGgmlExecutor {
    fn default() -> Self {
        let limits = SessionPoolLimits::new(
            4,
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
            4,
        );
        Self {
            executor: ModelExecutor::new("openasr-nemotron-streaming-owner", limits),
        }
    }
}

impl NemotronStreamingGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.executor.evict(pack_content_id);
    }
}

impl NemotronStages {
    fn cpu(resolved: ResolvedFamilyRuntimeInput) -> Option<[GgmlCpuGraphConfig; 2]> {
        let backend = resolved.backend();
        let config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(backend);
        SessionRequest::cpu_stages(backend, config, config, resolved.reuse_mode())
    }
}

fn check_request(
    executor: &'static str,
    family: &crate::GgmlFamilyAdapterDescriptor,
    options: &crate::models::ggml_asr_executor::GgmlAsrExecutionOptions,
) -> Result<(), GgmlAsrExecutionError> {
    if family.adapter_id != ADAPTER {
        return Err(GgmlAsrExecutionError::executor_failed(
            executor,
            family.adapter_id,
            "unexpected Nemotron streaming adapter",
        ));
    }
    if options
        .phrase_bias
        .as_ref()
        .is_some_and(|bias| !bias.is_empty())
    {
        return Err(GgmlAsrExecutionError::PhraseBiasUnsupported {
            adapter_id: family.adapter_id,
            model_family: family.model_family,
        });
    }
    Ok(())
}

fn aligned_words(
    tokens: &[String],
    ids: &[u32],
    frames: &[usize],
    probabilities: &[f32],
    duration: f32,
) -> Result<Vec<WordTimestamp>, String> {
    if frames.len() != ids.len() || probabilities.len() != ids.len() {
        return Err("Nemotron streaming emission alignment mismatch".into());
    }
    // The encoder advances eight 10 ms hops. Multiple non-blanks may
    // share one frame, and the last frame may cover only a partial hop.
    let mut pieces = Vec::with_capacity(ids.len());
    for ((&id, &frame), &probability) in ids.iter().zip(frames).zip(probabilities) {
        let token = tokenizer::piece(tokens, id)?;
        if !token.is_empty() {
            pieces.push(TimedSentencePieceToken {
                token,
                start_seconds: (frame as f32 * 0.08).min(duration),
                end_seconds: (frame.saturating_add(1) as f32 * 0.08).min(duration),
                probability: Some(probability),
            });
        }
    }
    Ok(assemble_sentencepiece_word_timestamps(pieces))
}

impl GgmlAsrViewExecutor for NemotronStreamingGgmlExecutor {
    fn unload_idle_state(&self) {
        self.executor.clear();
    }
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        NemotronStreamingGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }
    fn executor_id(&self) -> &'static str {
        FILE
    }
    fn supports_phrase_bias(&self) -> bool {
        false
    }
    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<GgmlAsrDecoderStateContract, GgmlAsrExecutionError> {
        Ok(GgmlAsrDecoderStateContract::NoPersistentState)
    }
    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        check_request(FILE, &request.selected_family, &request.request_options)?;
        let fail = |reason: String| GgmlAsrExecutionError::executor_failed(FILE, ADAPTER, reason);
        let demand = (request.resolved_runtime.backend() == GgmlCpuGraphBackend::Cpu)
            .then(CpuSessionDemand::preparing);
        #[cfg(test)]
        tests::on_preparing();
        let mut stream = Stream::new(request.request_options.language.as_deref()).map_err(fail)?;
        let samples = request.prepared_audio.samples_f32.to_vec();
        let timestamps = request.request_options.word_timestamps;
        let control = Arc::clone(&request.execution_context.control);
        let resolved = request.resolved_runtime;
        let session = self
            .executor
            .checkout_file(
                request,
                NemotronStages(resolved.backend()),
                (resolved.backend() == GgmlCpuGraphBackend::Cpu).then(|| {
                    let config = GgmlCpuGraphConfig::runtime_default_for_resolved_backend(
                        resolved.backend(),
                    );
                    [config; 2]
                }),
            )
            .map_err(|error| fail(error.to_string()))?;
        drop(demand);
        let progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        let transcription = session
            .run_encoder(move |runtime, _| {
                let canceled = || control.is_canceled();
                let mut completed = 0;
                for chunk in samples.chunks(5120) {
                    stream.push(runtime, chunk, false, &canceled)?;
                    completed += chunk.len();
                    if completed < samples.len()
                        && let Some(observer) = &progress
                    {
                        observer.report(completed, samples.len());
                    }
                }
                stream.push(runtime, &[], true, &canceled)?;
                let text = tokenizer::decode(&runtime.tokens, &stream.ids)?;
                let duration = samples.len() as f32 / 16_000.0;
                let words = if timestamps {
                    aligned_words(
                        &runtime.tokens,
                        &stream.ids,
                        &stream.frames,
                        &stream.probabilities,
                        duration,
                    )?
                } else {
                    Vec::new()
                };
                if !samples.is_empty()
                    && let Some(observer) = progress
                {
                    observer.report(samples.len(), samples.len());
                }
                Ok(Transcription::segment_if_nonempty(
                    text, duration, words, None,
                ))
            })
            .map_err(|error| fail(error.to_string()))?;
        Ok(GgmlAsrExecutionResult {
            transcription,
            carry_context: None,
            decode_truncation: None,
        })
    }
}

impl GgmlAsrStreamingExecutor for NemotronStreamingGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        SESSION
    }
    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        check_request(SESSION, &request.selected_family, &request.request_options)?;
        let fail =
            |reason: String| GgmlAsrExecutionError::executor_failed(SESSION, ADAPTER, reason);
        let stream = Stream::new(request.request_options.language.as_deref()).map_err(fail)?;
        let resolved = request.resolved_runtime;
        let session = self
            .executor
            .checkout(
                &request.verified_pack,
                resolved,
                NemotronStages(resolved.backend()),
                NemotronStages::cpu(resolved),
                Arc::new(TranscriptionControl::detached()),
            )
            .map_err(|error| fail(error.to_string()))?;
        let decoder = IncrementalDecoder::new(request, session, stream);
        let suffix = &request.session_context.session_id.0;
        let driver = FrameSyncStreamingTranscriptDriver::new(
            SESSION,
            ADAPTER,
            format!("utt_{suffix}"),
            format!("seg_{suffix}"),
            1,
            decoder,
        );
        Ok(Box::new(GgmlAsrStreamingTranscriptSession::new(
            SESSION, request, driver,
        )?))
    }
    fn unload_idle_state(&self) {
        self.executor.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    thread_local! {
        static PREPARING_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(super) fn on_preparing() {
        PREPARING_HOOK.with(|hook| {
            if let Some(hook) = hook.borrow_mut().take() {
                hook();
            }
        });
    }

    #[test]
    fn silent_stream_limit_does_not_block_nemotron_cpu_file() {
        use crate::models::ggml_asr_executor::{
            GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrPreparedAudioView,
        };
        use crate::models::native_execution_services::{
            ActivationReservationContext, current_execution_lane_key,
            install_activation_reservation_context, install_native_execution_services,
            install_resolved_execution_lane, test_native_execution_services,
        };
        use crate::testing::write_tiny_gguf_runtime_source;
        use std::sync::mpsc;
        use std::time::Duration;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("nemotron.oasr");
        let spec =
            crate::arch::SkeletonFixtureKind::NemotronStreaming.build_runtime_ready_fixture();
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let proof = GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
        let pack = crate::models::pack_verifier::VerifiedPack::from_unverified_preflight_for_test(
            proof,
            crate::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID,
        );
        let services = test_native_execution_services();
        let _services = install_native_execution_services(&services);
        let _cohort =
            install_activation_reservation_context(Some(ActivationReservationContext::mint()));
        let resolved = ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::Never,
        );
        let lane = current_execution_lane_key(resolved.backend());
        let family =
            crate::arch::builtin_adapter_descriptor(crate::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID);
        let request = GgmlAsrStreamingSessionRequest {
            execution_services: Arc::clone(&services),
            decoder_state: GgmlAsrDecoderState::NoPersistentState,
            verified_pack: pack.clone(),
            selected_family: family.clone(),
            request_options: Default::default(),
            configured_diarize: false,
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime: resolved,
            execution_lane: lane.clone(),
            final_text_processor: None,
            session_context: crate::NativeAsrSessionContext::new("nemotron-silent-limit"),
            session_config: crate::NativeAsrStreamingSessionConfig::new().into(),
        };
        let executor = NemotronStreamingGgmlExecutor {
            executor: ModelExecutor::new(
                "nemotron-silent-limit",
                SessionPoolLimits::new(1, u64::MAX, 1),
            ),
        };
        let stream = executor.start_streaming_session(&request).unwrap();
        let control = Arc::new(TranscriptionControl::new());
        let file = GgmlAsrExecutionViewRequest {
            execution_services: Arc::clone(&services),
            decoder_state: GgmlAsrDecoderState::NoPersistentState,
            verified_pack: pack,
            selected_family: family,
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(Vec::new()),
            request_options: Default::default(),
            backend_preference: GgmlAsrBackendPreference::CpuOnly,
            resolved_runtime: resolved,
            execution_context: Arc::new(crate::RequestExecutionContext::new(
                None,
                Arc::clone(&control),
            )),
        };
        std::thread::scope(|scope| {
            let (tx, rx) = mpsc::channel();
            let executor = &executor;
            let services = &services;
            scope.spawn(move || {
                let _services = install_native_execution_services(services);
                let _lane = install_resolved_execution_lane(lane);
                let _cohort = install_activation_reservation_context(Some(
                    ActivationReservationContext::files(1),
                ));
                tx.send(executor.execute_view(&file)).unwrap();
            });
            let result = rx.recv_timeout(Duration::from_secs(60));
            if result.is_err() {
                control.request_cancel();
            }
            drop(stream);
            result
                .expect("silent Nemotron stream blocked CPU file")
                .expect("CPU file failed");
        });
    }

    #[test]
    fn concurrent_nemotron_files_announce_preparing_before_checkout() {
        use crate::models::ggml_asr_executor::{
            GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrPreparedAudioView,
        };
        use crate::models::native_execution_services::{
            ActivationReservationContext, current_execution_lane_key,
            install_activation_reservation_context, install_native_execution_services,
            install_resolved_execution_lane, test_native_execution_services,
        };
        use std::sync::mpsc;
        use std::time::Duration;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("nemotron.oasr");
        let spec =
            crate::arch::SkeletonFixtureKind::NemotronStreaming.build_runtime_ready_fixture();
        crate::testing::write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let source = crate::validate_ggml_runtime_source_path(&path).unwrap();
        let proof = GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
        let pack = crate::models::pack_verifier::VerifiedPack::from_unverified_preflight_for_test(
            proof,
            crate::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID,
        );
        let services = test_native_execution_services();
        let _services = install_native_execution_services(&services);
        let resolved = ResolvedFamilyRuntimeInput::resolve(
            Some(crate::ggml_runtime::RequestBackendPreference::CpuOnly),
            crate::ggml_runtime::AutoGpuPolicy::Never,
        );
        let lane = current_execution_lane_key(resolved.backend());
        let executor = NemotronStreamingGgmlExecutor {
            executor: ModelExecutor::new(
                "nemotron-preparing-test",
                SessionPoolLimits::new(2, u64::MAX, 2),
            ),
        };
        let cohort = ActivationReservationContext::files(2);
        std::thread::scope(|scope| {
            let (ready_tx, ready_rx) = mpsc::channel();
            let mut releases = Vec::new();
            let mut jobs = Vec::new();
            for _ in 0..2 {
                let (release_tx, release_rx) = mpsc::channel();
                releases.push(release_tx);
                let ready_tx = ready_tx.clone();
                let services = Arc::clone(&services);
                let pack = pack.clone();
                let lane = lane.clone();
                let executor = &executor;
                jobs.push(scope.spawn(move || {
                    let _services = install_native_execution_services(&services);
                    let _lane = install_resolved_execution_lane(lane);
                    let _cohort = install_activation_reservation_context(Some(cohort));
                    PREPARING_HOOK.with(|slot| {
                        *slot.borrow_mut() = Some(Box::new(move || {
                            ready_tx.send(()).unwrap();
                            release_rx.recv_timeout(Duration::from_secs(30)).unwrap();
                        }))
                    });
                    let file = GgmlAsrExecutionViewRequest {
                        execution_services: Arc::clone(&services),
                        decoder_state: GgmlAsrDecoderState::NoPersistentState,
                        verified_pack: pack,
                        selected_family: crate::arch::builtin_adapter_descriptor(
                            crate::NEMOTRON_STREAMING_GGML_ARCHITECTURE_ID,
                        ),
                        prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(Vec::new()),
                        request_options: Default::default(),
                        backend_preference: GgmlAsrBackendPreference::CpuOnly,
                        resolved_runtime: resolved,
                        execution_context: Arc::new(crate::RequestExecutionContext::uncancellable(
                            "nemotron-preparing",
                        )),
                    };
                    executor.execute_view(&file)
                }));
            }
            for _ in 0..2 {
                ready_rx.recv_timeout(Duration::from_secs(30)).unwrap();
            }
            let preparing =
                crate::models::native_execution_services::session::test_cpu_preparing_count();
            for release in releases {
                release.send(()).unwrap();
            }
            for job in jobs {
                job.join().unwrap().unwrap();
            }
            assert_eq!(
                preparing, 2,
                "both actual CPU file requests must announce demand before checkout"
            );
        });
    }

    #[test]
    fn emission_times_include_shared_and_partial_frames() {
        let vocab = vec!["▁one".into(), "▁tw".into(), "o".into()];
        let words = aligned_words(&vocab, &[0, 1, 2], &[1, 1, 2], &[0.9, 0.5, 0.75], 0.19).unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].start, 0.08);
        assert_eq!(words[1].start, words[0].start);
        assert_eq!(words[1].word, "two");
        assert_eq!(words[1].end, 0.19);
        assert_eq!(words[1].confidence, Some(0.625));
        assert!(aligned_words(&vocab, &[0], &[], &[1.0], 0.1).is_err());
        assert!(aligned_words(&vocab, &[0], &[1], &[], 0.1).is_err());
    }
}
