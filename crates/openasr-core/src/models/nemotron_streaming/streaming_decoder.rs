//! Monotonic transcript deltas for the shared frame-synchronous session.
use crate::arch::{NEMOTRON_STREAMING_GGML_ADAPTER_ID, NEMOTRON_STREAMING_SESSION_COMPONENT_ID};
use crate::models::frame_sync_streaming_driver::IncrementalAudioDecoder;
use crate::models::ggml_asr_executor::{GgmlAsrExecutionError, GgmlAsrStreamingSessionRequest};
use crate::models::graph_runtime_config::install_request_inference_threads_override;
use crate::models::native_execution_services::{
    install_native_execution_services, install_resolved_execution_lane,
};
use crate::models::sentencepiece_word_timestamps::WORD_START_MARKER;

use super::executor::RuntimeSession;
use super::runtime::Stream;
use super::tokenizer;

/// SentencePiece decode trims outer whitespace. Delay a trailing boundary
/// until its right neighbor is known, even across empty/blank chunks.
#[derive(Default)]
struct TextDelta {
    started: bool,
    pending: String,
}

impl TextDelta {
    fn append(&mut self, tokens: &[String], ids: &[u32]) -> Result<String, String> {
        let mut delta = String::new();
        for &id in ids {
            for ch in tokenizer::piece(tokens, id)?.chars() {
                let ch = if ch == WORD_START_MARKER { ' ' } else { ch };
                if ch.is_whitespace() {
                    if self.started {
                        self.pending.push(ch);
                    }
                } else {
                    delta.push_str(&self.pending);
                    self.pending.clear();
                    delta.push(ch);
                    self.started = true;
                }
            }
        }
        Ok(delta)
    }
}

pub(super) struct IncrementalDecoder {
    request: GgmlAsrStreamingSessionRequest,
    session: RuntimeSession,
    state: Option<(Stream, TextDelta)>,
}

impl IncrementalDecoder {
    pub(super) fn new(
        request: &GgmlAsrStreamingSessionRequest,
        session: RuntimeSession,
        stream: Stream,
    ) -> Self {
        Self {
            request: request.clone(),
            session,
            state: Some((stream, TextDelta::default())),
        }
    }

    fn advance(&mut self, samples: &[f32], finish: bool) -> Result<String, GgmlAsrExecutionError> {
        let fail = |reason: String| {
            GgmlAsrExecutionError::executor_failed(
                NEMOTRON_STREAMING_SESSION_COMPONENT_ID,
                NEMOTRON_STREAMING_GGML_ADAPTER_ID,
                reason,
            )
        };
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(fail(
                "Nemotron streaming requires finite PCM samples".into(),
            ));
        }
        let _scope = install_native_execution_services(self.request.execution_services.as_ref());
        let _lane = install_resolved_execution_lane(self.request.execution_lane.clone());
        let _threads = install_request_inference_threads_override(
            self.request.request_options.inference_threads,
        );
        // Move the utterance state into the runtime's owning thread. Only a
        // successful non-final operation can leave a resumable stream.
        let (mut stream, mut text) = self
            .state
            .take()
            .ok_or_else(|| fail("inactive Nemotron stream".into()))?;
        let samples = samples.to_vec();
        let (stream, text, delta) = self
            .session
            .run_encoder(move |runtime, _| {
                stream.push(
                    runtime,
                    &samples,
                    finish,
                    &crate::ggml_runtime::thread_job_cancel_requested,
                )?;
                let delta = text.append(&runtime.tokens, &stream.ids)?;
                stream.ids.clear();
                stream.frames.clear();
                stream.probabilities.clear();
                Ok((stream, text, delta))
            })
            .map_err(|error| fail(error.to_string()))?;
        if !finish {
            self.state = Some((stream, text));
        }
        Ok(delta)
    }
}

impl IncrementalAudioDecoder for IncrementalDecoder {
    fn accept_samples(&mut self, samples: &[f32]) -> Result<String, GgmlAsrExecutionError> {
        self.advance(samples, false)
    }
    fn finish(&mut self) -> Result<String, GgmlAsrExecutionError> {
        self.advance(&[], true)
    }
    fn reset(&mut self) {
        // The language was validated at session creation. If initialization
        // ever fails on reset, reject further input rather than reuse history.
        self.state = Stream::new(self.request.request_options.language.as_deref())
            .ok()
            .map(|stream| (stream, TextDelta::default()));
    }
    fn rebase_after_soft_split(&mut self) -> Result<(), GgmlAsrExecutionError> {
        if let Some((stream, text)) = &mut self.state {
            stream.clear_uncommitted_frames();
            *text = TextDelta::default();
        }
        Ok(())
    }
    fn warm_up(&mut self) -> Result<(), GgmlAsrExecutionError> {
        let result = self.advance(&[0.0; 4040], false);
        self.reset();
        result.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incremental_decode_is_append_only_and_matches_batch() {
        let tokens = vec![
            "▁".into(),
            "▁Hi".into(),
            "你".into(),
            "好".into(),
            "!".into(),
        ];
        let ids = [0, 1, 0, 2, 3, 4, 0];
        for split in 0..=ids.len() {
            let mut text = TextDelta::default();
            let mut out = text.append(&tokens, &ids[..split]).unwrap();
            assert_eq!(out, tokenizer::decode(&tokens, &ids[..split]).unwrap());
            out.push_str(&text.append(&tokens, &[]).unwrap());
            out.push_str(&text.append(&tokens, &ids[split..]).unwrap());
            assert_eq!(out, tokenizer::decode(&tokens, &ids).unwrap());
            assert_eq!(out, "Hi 你好!");
        }
    }
}
