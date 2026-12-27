//! The shared frame-sync text driver cannot carry word timestamps. Keep its
//! timeline and session contracts, but publish cumulative timed revisions.
use super::super::graph_host::{admit_graph_host_string, admit_graph_host_vec};
use super::super::runtime_owner::RuntimePool;
use super::{
    ADAPTER, HeadOutput, NativeStream, SESSION, StreamBatchLimit, check_cancellation, select,
};
use crate::models::ggml_asr_executor::{GgmlAsrExecutionError, GgmlAsrStreamingSessionRequest};
use crate::models::ggml_streaming_audio::FrameTimeline;
use crate::models::ggml_streaming_session::{
    GgmlAsrStreamingTranscriptDriver, GgmlAsrStreamingTranscriptUpdate as Update,
};
use crate::models::graph_runtime_config::install_request_inference_threads_override;
use crate::models::native_execution_services::{
    ExecutionLaneKey, NativeExecutionServices, install_native_execution_services,
    install_resolved_execution_lane,
};
use crate::models::pack_verifier::VerifiedPack;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryCapacity,
    SystemMemoryOwner,
};
use crate::{RealtimeAudioFrame, RealtimeTranscriptWord, TranscriptUpdate};
use std::sync::Arc;

fn fail(reason: String) -> GgmlAsrExecutionError {
    GgmlAsrExecutionError::executor_failed(SESSION, ADAPTER, reason)
}

// A checkout belongs to a single utterance, not the session lifetime.
// Initial admission still happens at session creation. A flush also serves
// close, so the next checkout must wait for actual audio, not reset.
struct Utterance<S> {
    stream: Option<S>,
    timeline: FrameTimeline,
    index: u64,
}

impl<S> Utterance<S> {
    fn new(stream: S) -> Self {
        Self {
            stream: Some(stream),
            timeline: FrameTimeline::default(),
            index: 1,
        }
    }

    fn push<O>(
        &mut self,
        frame: &RealtimeAudioFrame,
        open: impl FnOnce() -> Result<S, String>,
        decode: impl FnOnce(&mut S) -> Result<O, String>,
    ) -> Result<O, String> {
        frame
            .format
            .validate_normalized()
            .map_err(|e| e.to_string())?;
        let duration = frame.duration_ms().map_err(|e| e.to_string())?;
        // FrameTimeline::observe calls end_ms(), which assumes this fits.
        frame
            .start_ms
            .checked_add(u64::from(duration))
            .ok_or("GigaAM frame end overflow")?;
        self.timeline.observe(frame).map_err(|e| e.to_string())?;
        let stream = if let Some(stream) = &mut self.stream {
            stream
        } else {
            self.stream.insert(open()?)
        };
        decode(stream)
    }

    fn drain<O>(
        &mut self,
        finish: impl FnOnce(&mut S) -> Result<O, String>,
    ) -> Result<Option<O>, String> {
        let stream = self.stream.take();
        if self.timeline.first_start_ms().is_none() {
            return Ok(None);
        }
        let mut stream = stream.ok_or("missing GigaAM stream for pending audio")?;
        let output = finish(&mut stream)?;
        self.index = self
            .index
            .checked_add(1)
            .ok_or("GigaAM utterance overflow")?;
        // Flush settles the current transcript but does not stop audio.
        // Preserve frame continuity until an explicit utterance reset.
        self.timeline.set_first_start_ms(None);
        Ok(Some(output))
    }
}

pub(super) struct Driver {
    services: Arc<NativeExecutionServices>,
    lane: ExecutionLaneKey,
    threads: Option<usize>,
    pack: VerifiedPack,
    pool: Arc<RuntimePool>,
    limit: StreamBatchLimit,
    timestamps: bool,
    current: Option<Utterance<NativeStream>>,
    raw: Option<bool>,
    session: SystemMemoryOwner<String>,
    revision: u64,
    previous: Option<SystemMemoryOwner<TranscriptUpdate>>,
    finished: bool,
}

impl Driver {
    pub(super) fn new(
        request: &GgmlAsrStreamingSessionRequest,
        pool: Arc<RuntimePool>,
        limit: StreamBatchLimit,
    ) -> Result<Self, GgmlAsrExecutionError> {
        request
            .session_config
            .audio_format
            .validate_normalized()
            .map_err(|e| fail(e.to_string()))?;
        let actor = pool
            .checkout(
                &request.verified_pack,
                &request.execution_lane,
                request.resolved_runtime.backend(),
                request.request_options.inference_threads,
            )
            .map_err(fail)?;
        let stream = NativeStream::new(
            &request.verified_pack,
            actor,
            limit,
            request.session_config.word_timestamps,
        )
        .map_err(fail)?;
        let session =
            admit_graph_host_string("gigaam.session.id", &request.session_context.session_id.0)
                .map_err(fail)?;
        Ok(Self {
            services: request.execution_services.clone(),
            lane: request.execution_lane.clone(),
            threads: request.request_options.inference_threads,
            pack: request.verified_pack.clone(),
            pool,
            limit,
            timestamps: request.session_config.word_timestamps,
            current: Some(Utterance::new(stream)),
            raw: request.request_options.gigaam.raw,
            session,
            revision: 1,
            previous: None,
            finished: false,
        })
    }

    fn transaction<O>(
        &mut self,
        run: impl FnOnce(&mut Self, &mut Utterance<NativeStream>) -> Result<O, String>,
    ) -> Result<O, GgmlAsrExecutionError> {
        let _scope = install_native_execution_services(&self.services);
        let _lane = install_resolved_execution_lane(self.lane.clone());
        let _threads = install_request_inference_threads_override(self.threads);
        let mut stream = self
            .current
            .take()
            .ok_or_else(|| fail("inactive GigaAM session".into()))?;
        match run(self, &mut stream).and_then(|value| {
            check_cancellation()?;
            Ok(value)
        }) {
            Ok(value) => {
                self.current = Some(stream);
                Ok(value)
            }
            Err(e) => {
                self.previous = None;
                Err(fail(e))
            }
        }
    }

    fn advance(
        &mut self,
        frame: Option<RealtimeAudioFrame>,
    ) -> Result<Vec<Update>, GgmlAsrExecutionError> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.transaction(|this, current| {
            let final_packet = frame.is_none();
            let index = current.index;
            let (delta, timeline) = if let Some(frame) = frame {
                let delta = current.push(
                    &frame,
                    || {
                        let actor = this.pool.checkout(
                            &this.pack,
                            &this.lane,
                            this.lane.backend(),
                            this.threads,
                        )?;
                        NativeStream::new(&this.pack, actor, this.limit, this.timestamps)
                    },
                    |stream| {
                        stream.advance(frame.samples().len(), false, || {
                            let mut pcm =
                                admit_graph_host_vec("gigaam.stream.pcm", frame.samples().len())?;
                            pcm.extend(frame.samples().iter().map(|&v| f32::from(v) / 32768.));
                            Ok(pcm)
                        })
                    },
                )?;
                (delta, current.timeline.clone())
            } else {
                let timeline = current.timeline.clone();
                let Some(delta) = current.drain(|stream| stream.push_pcm(&[], true))? else {
                    return Ok(Vec::new());
                };
                (delta, timeline)
            };
            let delta = select(delta, this.raw);
            if (!final_packet || this.previous.is_none())
                && delta.text.is_empty()
                && delta.words.is_empty()
            {
                return Ok(Vec::new());
            }
            let mut next = this.snapshot(delta, &timeline, index)?;
            let mut updates = admit_graph_host_vec("gigaam.stream.revision", 1)?;
            if final_packet {
                this.previous = None;
            } else {
                this.previous = Some(admit_update(update_bytes(&next)?, || Ok((*next).clone()))?);
            }
            // The session API takes ownership of the event. The retained
            // revision has its own lease and is never borrowed by callers.
            let event = std::mem::replace(&mut *next, TranscriptUpdate::new("", "", 0, "", 0, 0));
            updates.push(if final_packet {
                Update::final_(event)
            } else {
                Update::partial(event)
            });
            this.revision = this
                .revision
                .checked_add(1)
                .ok_or("GigaAM revision overflow")?;
            Ok(std::mem::take(&mut *updates))
        })
    }

    fn snapshot(
        &self,
        delta: HeadOutput,
        timeline: &FrameTimeline,
        utterance: u64,
    ) -> Result<SystemMemoryOwner<TranscriptUpdate>, String> {
        let previous = self.previous.as_deref();
        let prefix = previous.map_or("", |p| p.text.as_str());
        let old_words = previous.map_or(&[][..], |p| p.words.as_slice());
        let len = prefix
            .len()
            .checked_add(delta.text.len())
            .ok_or("GigaAM text overflow")?;
        let count = old_words
            .len()
            .checked_add(delta.words.len())
            .ok_or("GigaAM word count overflow")?;
        let mut quote = SystemMemoryCapacity::default();
        quote.add_usize(len, "text")?;
        for _ in 0..2 {
            quote.add_usize(self.session.len(), "session")?;
            quote.add_usize(4 + 1 + 20, "identifier")?;
        }
        quote.add_usize(
            count
                .checked_mul(size_of::<RealtimeTranscriptWord>())
                .ok_or("GigaAM words overflow")?,
            "words",
        )?;
        for word in old_words {
            quote.add_usize(word.word.len(), "word")?;
        }
        for word in delta.words.iter() {
            quote.add_usize(word.word.len(), "word")?;
        }
        admit_update(quote.finish(), || {
            let mut text = String::new();
            text.try_reserve_exact(len).map_err(|e| e.to_string())?;
            text.push_str(prefix);
            text.push_str(&delta.text);
            let start = timeline.first_start_ms().unwrap_or(0);
            let end = timeline.next_start_ms().unwrap_or(start);
            let mut words = Vec::new();
            words.try_reserve_exact(count).map_err(|e| e.to_string())?;
            words.extend_from_slice(old_words);
            let ms = |seconds: f32| {
                start
                    .checked_add((f64::from(seconds) * 1000.).round() as u64)
                    .ok_or("GigaAM timestamp overflow")
            };
            for word in delta.words.iter() {
                words.push(RealtimeTranscriptWord {
                    word: word.word.clone(),
                    start_ms: ms(word.start)?,
                    end_ms: ms(word.end)?,
                    confidence: word.confidence,
                });
            }
            let id = |prefix: &str| {
                if utterance == 1 {
                    format!("{prefix}_{}", self.session.as_str())
                } else {
                    format!("{prefix}_{}_{:06}", self.session.as_str(), utterance)
                }
            };
            Ok(
                TranscriptUpdate::new(id("utt"), id("seg"), self.revision, text, start, end)
                    .with_words(words),
            )
        })
    }
}

fn update_bytes(update: &TranscriptUpdate) -> Result<u64, String> {
    let mut actual = SystemMemoryCapacity::default();
    actual.add_string(&update.utterance_id.0, "utterance")?;
    actual.add_string(&update.segment_id.0, "segment")?;
    actual.add_string(&update.text, "text")?;
    actual.add_vec(&update.words, "words")?;
    for word in &update.words {
        actual.add_string(&word.word, "word")?;
    }
    Ok(actual.finish())
}
fn admit_update(
    bytes: u64,
    build: impl FnOnce() -> Result<TranscriptUpdate, String>,
) -> Result<SystemMemoryOwner<TranscriptUpdate>, String> {
    let quote = SystemMemoryAllocationQuote::new("gigaam.stream.transcript", bytes, bytes)
        .map_err(|e| e.to_string())?;
    SystemMemoryOwner::try_allocate(quote, || {
        let update = build()?;
        let bytes = update_bytes(&update)?;
        Ok(SystemMemoryAllocationOutcome::new(update, bytes, bytes))
    })
    .map_err(|e| e.to_string())
}

impl GgmlAsrStreamingTranscriptDriver for Driver {
    fn push_audio(
        &mut self,
        frame: RealtimeAudioFrame,
    ) -> Result<Vec<Update>, GgmlAsrExecutionError> {
        self.advance(Some(frame))
    }
    fn flush_updates(&mut self) -> Result<Vec<Update>, GgmlAsrExecutionError> {
        self.advance(None)
    }
    fn finish_updates(&mut self) -> Result<Vec<Update>, GgmlAsrExecutionError> {
        let updates = self.advance(None)?;
        self.finished = true;
        Ok(updates)
    }
    fn reset_utterance(&mut self) -> Result<(), GgmlAsrExecutionError> {
        self.transaction(|this, current| {
            if !this.finished {
                return Err("GigaAM reset requires a finished utterance".into());
            }
            current.timeline = FrameTimeline::default();
            this.finished = false;
            Ok(())
        })
    }
    fn cancel(&mut self) -> Result<(), GgmlAsrExecutionError> {
        self.current = None;
        self.previous = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RealtimeAudioFormat;
    use std::rc::Rc;

    fn frame(seq: u64, start_ms: u64) -> RealtimeAudioFrame {
        RealtimeAudioFrame::new(
            seq,
            start_ms,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            vec![0; 160],
        )
        .unwrap()
    }

    #[test]
    fn flush_decodes_pending_audio_once_releases_checkout_and_accepts_new_audio() {
        let first = Rc::new(1);
        let second = Rc::new(2);
        let mut current = Utterance::new(first.clone());
        current
            .push(&frame(1, 10), || panic!("already admitted"), |_| Ok(()))
            .unwrap();
        assert_eq!(current.drain(|owner| Ok(**owner)).unwrap(), Some(1));
        assert_eq!(Rc::strong_count(&first), 1);
        assert_eq!(current.index, 2);
        assert_eq!(
            current.drain::<()>(|_| panic!("duplicate final")).unwrap(),
            None
        );
        assert_eq!(current.index, 2);
        // Flush does not reset the session's input clock or sequence.
        assert!(
            current
                .push(&frame(2, 21), || panic!("noncontiguous"), |_| Ok(()))
                .is_err()
        );
        current
            .push(&frame(2, 20), || Ok(second.clone()), |_| Ok(()))
            .unwrap();
        assert_eq!(current.timeline.first_start_ms(), Some(20));
        assert_eq!(current.drain(|owner| Ok(**owner)).unwrap(), Some(2));
        assert_eq!(Rc::strong_count(&second), 1);
    }

    #[test]
    fn empty_close_releases_all_slots_without_fabricating_a_final() {
        let owner = Rc::new(());
        let mut sessions: Vec<_> = (0..4).map(|_| Utterance::new(owner.clone())).collect();
        for session in &mut sessions {
            assert!(
                session
                    .drain::<()>(|_| panic!("empty stream"))
                    .unwrap()
                    .is_none()
            );
            assert_eq!(session.index, 1);
        }
        assert_eq!(Rc::strong_count(&owner), 1);
        sessions[0]
            .push(&frame(1, 0), || Ok(owner.clone()), |_| Ok(()))
            .unwrap();
        assert!(
            sessions[0]
                .drain::<()>(|_| Err("tail failure".into()))
                .is_err()
        );
        assert_eq!(Rc::strong_count(&owner), 1);
    }

    #[test]
    fn checked_frame_end_precedes_observation_and_inference() {
        let mut current = Utterance::new(());
        for start in [u64::MAX, u64::MAX - 9] {
            let result = current.push::<()>(
                &frame(1, start),
                || panic!("unexpected checkout"),
                |_| panic!("overflow reached decode"),
            );
            assert_eq!(result.unwrap_err(), "GigaAM frame end overflow");
            assert_eq!(current.timeline, FrameTimeline::default());
        }
        current
            .push(
                &frame(1, u64::MAX - 10),
                || panic!("already admitted"),
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(current.timeline.next_start_ms(), Some(u64::MAX));
    }
}
