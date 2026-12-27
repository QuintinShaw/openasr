//! GigaAM offline and native streaming dispatch share the verified actor pool.
mod native_stream;
mod streaming;
use super::decode::DualHeads;
use super::output::{Clock, HeadOutput};
use super::publication::Published;
use super::runtime_owner::RuntimePool;
use super::runtime_stream::check_cancellation;
use super::stream_limit::StreamBatchLimit;
use super::tokenizer::load_tokenizers;
use crate::NativeAsrSession;
use crate::api::backend::{Segment, Transcription};
use crate::arch::{
    GIGAAM_EXECUTOR_COMPONENT_ID as FILE, GIGAAM_GGML_ADAPTER_ID as ADAPTER,
    GIGAAM_SESSION_COMPONENT_ID as SESSION,
};
use crate::models::ggml_asr_executor::GgmlAsrSamplesView;
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderStateContract, GgmlAsrDecoderStatePlanningInput, GgmlAsrExecutionError,
    GgmlAsrExecutionOptions, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor,
};
use crate::models::ggml_streaming_session::GgmlAsrStreamingTranscriptSession;
use crate::models::native_execution_services::{
    install_native_execution_services, install_resolved_execution_lane,
};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryOwner,
};
pub(super) use native_stream::NativeStream;

#[derive(Default)]
pub(crate) struct GigaamGgmlExecutor {
    runtime_pool: std::sync::Arc<RuntimePool>,
}

impl GigaamGgmlExecutor {
    pub(crate) fn evict_prepared_runtime_content_id(&self, content_id: &str) {
        self.runtime_pool.evict(content_id);
    }
}

fn check_request(
    executor: &'static str,
    family: &crate::GgmlFamilyAdapterDescriptor,
    options: &GgmlAsrExecutionOptions,
) -> Result<(), GgmlAsrExecutionError> {
    if family.adapter_id != ADAPTER {
        return Err(GgmlAsrExecutionError::executor_failed(
            executor,
            family.adapter_id,
            "unexpected GigaAM adapter",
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
    if executor == FILE && options.gigaam.future_context_ms.is_some() {
        return Err(GgmlAsrExecutionError::executor_failed(
            executor,
            ADAPTER,
            "GigaAM future context requires native streaming",
        ));
    }
    check_cancellation().map_err(|e| GgmlAsrExecutionError::executor_failed(executor, ADAPTER, e))
}

impl GgmlAsrViewExecutor for GigaamGgmlExecutor {
    fn unload_idle_state(&self) {
        self.runtime_pool.clear();
    }
    fn evict_prepared_runtime_content_id(&self, content_id: &str) {
        GigaamGgmlExecutor::evict_prepared_runtime_content_id(self, content_id);
    }
    fn executor_id(&self) -> &'static str {
        FILE
    }
    fn supports_phrase_bias(&self) -> bool {
        false
    }
    fn decoder_state_contract(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<GgmlAsrDecoderStateContract, GgmlAsrExecutionError> {
        Ok(GgmlAsrDecoderStateContract::NoPersistentState)
    }
    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let _scope = install_native_execution_services(&request.execution_services);
        let mut output = select(
            self.execute_dual(request)?,
            request.request_options.gigaam.raw,
        );
        let duration = request.prepared_audio.samples_f32.len() as f32 / 16_000.;
        let transcription = if output.text.is_empty() {
            Transcription::default()
        } else {
            // The public result owns the text and words. Admit the extra
            // segment and text copy before transferring those allocations.
            let bytes = output
                .text
                .len()
                .checked_add(size_of::<Segment>())
                .ok_or_else(|| {
                    GgmlAsrExecutionError::executor_failed(FILE, ADAPTER, "GigaAM segment overflow")
                })? as u64;
            let fail = |e: crate::models::system_memory_owner::SystemMemoryOwnerError| {
                GgmlAsrExecutionError::executor_failed(FILE, ADAPTER, e.to_string())
            };
            let quote = SystemMemoryAllocationQuote::new("gigaam.output.segment", bytes, bytes)
                .map_err(fail)?;
            let mut result = SystemMemoryOwner::try_allocate(quote, || {
                let result = Transcription::segment_if_nonempty(
                    std::mem::take(&mut *output.text),
                    duration,
                    std::mem::take(&mut *output.words),
                    None,
                );
                let mut actual =
                    crate::models::system_memory_owner::SystemMemoryCapacity::default();
                actual.add_vec(&result.segments, "segments")?;
                for segment in &result.segments {
                    actual.add_string(&segment.text, "segment text")?;
                }
                Ok(SystemMemoryAllocationOutcome::new(
                    result,
                    actual.finish(),
                    actual.finish(),
                ))
            })
            .map_err(fail)?;
            std::mem::take(&mut *result)
        };
        check_cancellation()
            .map_err(|e| GgmlAsrExecutionError::executor_failed(FILE, ADAPTER, e))?;
        Ok(GgmlAsrExecutionResult {
            transcription,
            carry_context: None,
            decode_truncation: None,
        })
    }
}

fn select(output: DualHeads<HeadOutput>, raw: Option<bool>) -> HeadOutput {
    if raw.unwrap_or(false) {
        output.raw
    } else {
        output.e2e
    }
}
fn cursors() -> DualHeads<Published> {
    DualHeads {
        raw: Published::default(),
        e2e: Published::default(),
    }
}
fn context_frames(context: Option<u16>) -> Result<usize, String> {
    match context.unwrap_or(320) {
        160 => Ok(4),
        320 => Ok(8),
        640 => Ok(16),
        _ => Err("GigaAM future context must be 160, 320 or 640 ms".into()),
    }
}

impl GigaamGgmlExecutor {
    pub(super) fn execute_dual(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<DualHeads<HeadOutput>, GgmlAsrExecutionError> {
        let options = &request.request_options;
        check_request(FILE, &request.selected_family, options)?;
        let fail = |reason: String| GgmlAsrExecutionError::executor_failed(FILE, ADAPTER, reason);
        let lane = request
            .execution_context
            .native_execution_lane()
            .ok_or_else(|| fail("missing GigaAM execution lane".into()))?;
        let backend = request.resolved_runtime.backend();
        if lane.backend() != backend {
            return Err(fail("GigaAM execution lane disagrees with backend".into()));
        }
        let _scope = install_native_execution_services(request.execution_services.as_ref());
        let _lane = install_resolved_execution_lane(lane.clone());
        let plan = GgmlAsrDecoderStatePlanningInput::for_offline_view_request(
            request.runtime_source_preflight(),
            &request.prepared_audio,
            options,
            backend,
        )?;
        let limit = StreamBatchLimit::from_invocation(8, plan.envelope)
            .map_err(|e| fail(format!("invalid GigaAM invocation: {e:?}")))?;
        let samples = &request.prepared_audio.samples_f32;
        if request.prepared_audio.channels != 1
            || samples.len() > plan.envelope.max_samples()
            || request.execution_context.control.is_canceled()
        {
            return Err(fail("canceled or oversized GigaAM invocation".into()));
        }
        let actor = self
            .runtime_pool
            .checkout(
                &request.verified_pack,
                lane,
                backend,
                options.inference_threads,
            )
            .map_err(fail)?;
        let count = samples.len();
        #[expect(
            clippy::large_enum_variant,
            reason = "Keep the borrowed PCM copy owner inline within the request memory budget"
        )]
        enum Pcm {
            Shared(crate::PcmSlice),
            BorrowedCopy(SystemMemoryOwner<Vec<f32>>),
        }
        let input = match samples {
            GgmlAsrSamplesView::Shared(pcm) => Pcm::Shared(pcm.clone()),
            GgmlAsrSamplesView::Borrowed(pcm) => {
                Pcm::BorrowedCopy(super::graph_host::admit_graph_host_copy(pcm).map_err(fail)?)
            }
        };
        let timestamps = options.word_timestamps;
        let pack = request.verified_pack.clone();
        let output = actor
            .call_mut_fallible(move |runtime| {
                let pcm = match &input {
                    Pcm::Shared(pcm) => pcm.as_slice(),
                    Pcm::BorrowedCopy(pcm) => pcm.as_slice(),
                };
                let tokens = load_tokenizers(&pack)?;
                runtime.offline_pcm(pcm, limit, tokens, |logs| {
                    cursors().project(logs, Clock::Offline { samples: count }, timestamps, true)
                })
            })
            .map_err(|e| fail(e.to_string()))?
            .map_err(fail)?;
        check_cancellation().map_err(fail)?;
        if request.execution_context.control.is_canceled() {
            return Err(fail("GigaAM inference canceled".into()));
        }
        if let Some(observer) = request.execution_context.decode_work_progress_observer() {
            observer.report(count, count);
        }
        Ok(output)
    }
}

impl GgmlAsrStreamingExecutor for GigaamGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        SESSION
    }
    fn unload_idle_state(&self) {
        self.runtime_pool.clear();
    }
    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        let options = &request.request_options;
        check_request(SESSION, &request.selected_family, options)?;
        let fail =
            |reason: String| GgmlAsrExecutionError::executor_failed(SESSION, ADAPTER, reason);
        let lane = &request.execution_lane;
        let backend = request.resolved_runtime.backend();
        if lane.backend() != backend {
            return Err(fail("GigaAM streaming lane disagrees with backend".into()));
        }
        let _scope = install_native_execution_services(request.execution_services.as_ref());
        let _lane = install_resolved_execution_lane(lane.clone());
        let plan = GgmlAsrDecoderStatePlanningInput::for_streaming_session(
            request.runtime_source_preflight(),
            options,
            backend,
        )?;
        let chunk = context_frames(options.gigaam.future_context_ms).map_err(fail)?;
        let limit = StreamBatchLimit::from_invocation(chunk, plan.envelope)
            .map_err(|e| fail(format!("invalid GigaAM stream envelope: {e:?}")))?;
        let driver = streaming::Driver::new(request, self.runtime_pool.clone(), limit)?;
        Ok(Box::new(GgmlAsrStreamingTranscriptSession::new(
            SESSION, request, driver,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn standard_result_selects_e2e_unless_raw_is_requested() {
        let head = |text: &str| HeadOutput {
            text: SystemMemoryOwner::without_allocation(text.to_owned()),
            words: SystemMemoryOwner::without_allocation(Vec::new()),
        };
        let outputs = || DualHeads {
            raw: head("raw"),
            e2e: head("e2e"),
        };
        for raw in [None, Some(false)] {
            assert_eq!(select(outputs(), raw).text.as_str(), "e2e");
        }
        assert_eq!(select(outputs(), Some(true)).text.as_str(), "raw");
    }

    #[test]
    fn context_uses_40ms_encoder_frames_and_rejects_other_durations() {
        assert_eq!(context_frames(None).unwrap(), 8);
        for ms in [160, 320, 640] {
            assert_eq!(context_frames(Some(ms)).unwrap(), usize::from(ms) / 40);
        }
        for ms in [0, 159, 240, 321, 641] {
            assert!(context_frames(Some(ms)).is_err());
        }
    }
}
