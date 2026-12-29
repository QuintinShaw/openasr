//! File and live audio use the same RNNT stream implementation.
//! Predictor state and acoustic history are always local to an utterance.

mod cpu;

use crate::NativeAsrSession;
use crate::api::backend::{Transcription, WordTimestamp};
use crate::arch::{
    NEMOTRON_STREAMING_EXECUTOR_COMPONENT_ID as FILE,
    NEMOTRON_STREAMING_GGML_ADAPTER_ID as ADAPTER,
    NEMOTRON_STREAMING_SESSION_COMPONENT_ID as SESSION,
};
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufRuntimeSourcePreflight};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout,
};
use crate::models::frame_sync_streaming_driver::FrameSyncStreamingTranscriptDriver;
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderStateContract, GgmlAsrExecutionError, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    GgmlAsrViewExecutor,
};
use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptSession;
use crate::models::native_execution_services::{ExecutionLaneKey, install_resolved_execution_lane};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::sentencepiece_word_timestamps::{
    TimedSentencePieceToken, assemble_sentencepiece_word_timestamps,
};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationTransactionError, SystemMemoryOwner,
};

use super::runtime::{Runtime, Stream};
use super::streaming_decoder::IncrementalDecoder;
use super::tokenizer;

type RuntimeKey = (PackContentKey, ExecutionLaneKey);
type NemotronStreamingRuntimePool = AdmittedPinnedRuntimeActorCheckoutPool<RuntimeKey, Runtime>;
pub(super) type RuntimeActor = PinnedRuntimeActorCheckout<RuntimeKey, Runtime>;

const MAX_SESSIONS: usize = 4;

pub(crate) struct NemotronStreamingGgmlExecutor {
    runtime_pool: NemotronStreamingRuntimePool,
    cpu: cpu::CpuCache,
}

impl Default for NemotronStreamingGgmlExecutor {
    fn default() -> Self {
        let limits = AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
            4,
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX),
            MAX_SESSIONS,
        );
        Self {
            cpu: cpu::CpuCache::new(limits),
            runtime_pool: AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-nemotron-streaming-owner",
                limits,
            ),
        }
    }
}

impl NemotronStreamingGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.cpu.evict(pack_content_id);
        self.runtime_pool
            .evict_where(|(key, _)| key.pack_content_id == pack_content_id);
    }

    fn checkout(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
        lane: &ExecutionLaneKey,
    ) -> Result<RuntimeActor, String> {
        if lane.backend() != backend {
            return Err("Nemotron streaming lane disagrees with resolved backend".into());
        }
        let _lane = install_resolved_execution_lane(lane.clone());
        let key = (
            PackContentKey::for_runtime_source(&preflight.runtime_source),
            lane.clone(),
        );
        self.runtime_pool.checkout_or_try_build_with(
            key,
            || {
                let quote = Runtime::memory_quote(preflight)?;
                Ok((quote.retained_bytes, (preflight.clone(), quote)))
            },
            move |(source, quote)| match SystemMemoryOwner::try_allocate_transaction(quote, || {
                let runtime = Runtime::new(&source, backend, None)?;
                let retained = runtime.retained_system_memory_bytes()?;
                Ok(SystemMemoryAllocationOutcome::new(
                    runtime, retained, retained,
                ))
            }) {
                Ok(owner) => Ok(owner),
                Err(SystemMemoryAllocationTransactionError::Allocation(reason)) => Err(reason),
                Err(SystemMemoryAllocationTransactionError::Capacity(err)) => Err(err.to_string()),
            },
            |err| err.to_string(),
        )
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
        self.cpu.clear();
        self.runtime_pool.clear();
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
        let mut stream = Stream::new(request.request_options.language.as_deref()).map_err(fail)?;
        let lane = request
            .execution_context
            .native_execution_lane()
            .ok_or_else(|| fail("missing Nemotron streaming execution lane".into()))?;
        let backend = request.resolved_runtime.backend();
        if lane.backend() != backend {
            return Err(fail(
                "Nemotron streaming lane disagrees with resolved backend".into(),
            ));
        }
        let _lane = install_resolved_execution_lane(lane.clone());
        let samples = request.prepared_audio.samples_f32.to_vec();
        let timestamps = request.request_options.word_timestamps;
        let control = std::sync::Arc::clone(&request.execution_context.control);
        let progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        let transcribe = move |runtime: &mut Runtime| -> Result<Transcription, String> {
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
        };
        let transcription = if let Some(session) = self.cpu.checkout(request).map_err(fail)? {
            session.run(
                crate::models::native_execution_services::session::Stage::Encoder,
                move |state| transcribe(&mut state.runtime),
            )
        } else {
            // A loose CPU pack must not leave a mapped actor in the live pool.
            let local;
            let owner = if backend == GgmlCpuGraphBackend::Cpu {
                local = Self::default();
                &local
            } else {
                self
            };
            owner
                .checkout(request.runtime_source_preflight(), backend, lane)
                .map_err(fail)?
                .call_mut_fallible(transcribe)
        }
        .map_err(|err| fail(err.to_string()))?
        .map_err(fail)?;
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
        let actor = self
            .checkout(
                request.runtime_source_preflight(),
                request.resolved_runtime.backend(),
                &request.execution_lane,
            )
            .map_err(fail)?;
        let decoder = IncrementalDecoder::new(request, actor, stream);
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
        self.cpu.clear();
        self.runtime_pool.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
