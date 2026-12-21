//! Session-local Sortformer state. Only the verified weight actor is shared.
//! The frame-sync decoder and the diarizer consume the same 16 kHz frames.
//! Commit speaker activity in 10 ms units, retaining right context for the
//! next block. A transcript boundary drains the tail without resetting IDs.
use super::{
    SpeakerId,
    cache::{CACHE, FIFO, History},
    policy,
};
use crate::{
    NativeAsrError, NativeAsrSession, NativeExecutionServices, PcmSlice, RealtimeAudioFrame,
    RealtimeEvent, RealtimeEventEnvelope, RealtimeTranscriptEvent,
    device::execution_policy::ExecutionIntent,
    models::{
        native_execution_services::install_native_execution_services,
        system_memory_owner::SystemMemoryOwner,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

const HOP: usize = 160;
const STRIDE: usize = 8 * HOP;
const BLOCK: usize = 32;
const LOOKAHEAD: usize = 4;

// Sortformer re-encodes the entire history with each incoming block.
// Keep ranked voice evidence plus a short contiguous tail for turn changes.
const SLOTS: usize = 64;
const RECENT: usize = 16;

fn failure(error: impl std::fmt::Display) -> NativeAsrError {
    NativeAsrError::SessionFailed {
        message: error.to_string(),
    }
}

#[derive(Default)]
struct Activity {
    votes: [u64; 8],
    overlap: u64,
}

impl Activity {
    fn observe(&mut self, scores: &[f32]) {
        for row in scores.chunks_exact(8) {
            // One speaker field cannot represent simultaneous voices. Do
            // not break an overlap tie by preferring the lowest channel.
            let mut active = row.iter().enumerate().filter(|(_, p)| **p > 0.5);
            if let Some((i, _)) = active.next() {
                if active.next().is_some() {
                    self.overlap = self.overlap.saturating_add(1);
                } else {
                    self.votes[i] = self.votes[i].saturating_add(1);
                }
            }
        }
    }

    fn dominant(&self) -> Option<usize> {
        let peak = *self.votes.iter().max()?;
        if peak < 5
            || peak <= self.overlap
            || self.votes.iter().filter(|v| **v == peak).count() != 1
        {
            return None;
        }
        self.votes.iter().position(|&v| v == peak)
    }
}

struct Speakers {
    policy: policy::Policy,
    threads: Option<u16>,
    history: History,
    // Prefix the uncommitted samples with one encoder stride of waveform
    // context. The centered STFT and pre-emphasis read across block edges.
    pending: Vec<f32>,
    activity: Activity,
    labels: [Option<SpeakerId>; 8],
    _scratch: SystemMemoryOwner<()>,
}

// Preserve one stride of left context and any uncommitted lookahead.
// A nonzero sample anywhere in that window still requires inference.
fn drain_digital_silence(pending: &mut Vec<f32>, samples: usize) -> bool {
    if pending.iter().any(|&x| x != 0.) {
        return false;
    }
    pending.truncate(pending.len() - samples);
    true
}

impl Speakers {
    fn push(&mut self, frame: &RealtimeAudioFrame) -> Result<(), NativeAsrError> {
        self.pending
            .extend(frame.samples().iter().map(|&x| f32::from(x) / 32768.));
        if self.pending.len() >= (1 + BLOCK + LOOKAHEAD) * STRIDE {
            self.process(BLOCK * STRIDE)?;
        }
        Ok(())
    }

    fn process(&mut self, samples: usize) -> Result<(), NativeAsrError> {
        let valid = samples / HOP;
        if valid == 0 {
            return Ok(());
        }
        if self.policy.compact_streaming_history
            && drain_digital_silence(&mut self.pending, samples)
        {
            return Ok(());
        }
        let frames = (self.pending.len() - STRIDE).div_ceil(STRIDE);
        let past = self.history.embeddings.len() / 512;
        let (fresh, probs, silence) = self
            .policy
            .infer(
                PcmSlice::from(self.pending.clone()),
                1,
                frames,
                self.history.embeddings.clone(),
                self.threads,
            )
            .map_err(failure)?;
        let committed = valid.div_ceil(8);
        if fresh.len() < committed * 512
            || probs.len() < (past + committed) * 64
            || silence.len() != 512
        {
            return Err(failure("invalid streaming speaker block shape"));
        }
        self.activity
            .observe(&probs[past * 64..past * 64 + valid * 8]);
        if self.policy.compact_streaming_history {
            self.history
                .commit::<SLOTS, RECENT>(&fresh, &probs, &silence, committed);
        } else {
            self.history
                .commit::<CACHE, FIFO>(&fresh, &probs, &silence, committed);
        }
        self.pending.drain(..samples);
        Ok(())
    }

    fn boundary(&mut self) -> Result<Option<usize>, NativeAsrError> {
        self.process(self.pending.len() - STRIDE)?;
        crate::stage_timing::log_detail_event(
            "nemotron_streaming_speakers",
            format_args!(
                "stage=activity frames={:?} overlap={}",
                self.activity.votes, self.activity.overlap
            ),
        );
        Ok(std::mem::take(&mut self.activity).dominant())
    }
    fn label(&mut self, channel: usize) -> String {
        let next = self.labels.iter().flatten().count() as u32;
        self.labels[channel].get_or_insert(SpeakerId(next)).label()
    }
}

struct JointSession {
    asr: Box<dyn NativeAsrSession>,
    speakers: Speakers,
    cancelled: Option<Arc<AtomicBool>>,
    failed: bool,
}

pub(crate) fn attach(
    asr: Box<dyn NativeAsrSession>,
    services: Arc<NativeExecutionServices>,
    intent: ExecutionIntent,
    threads: Option<u16>,
) -> Result<Box<dyn NativeAsrSession>, NativeAsrError> {
    let _scope = install_native_execution_services(&services);
    let scratch =
        SystemMemoryOwner::try_reserve_invocation("nemotron.streaming.speaker-state", 8 << 20)
            .map_err(failure)?;
    let policy = policy::load(services, intent).map_err(failure)?;
    Ok(Box::new(JointSession {
        asr,
        cancelled: None,
        failed: false,
        speakers: Speakers {
            policy,
            threads,
            history: History::default(),
            pending: vec![0.; STRIDE],
            activity: Activity::default(),
            labels: [None; 8],
            _scratch: scratch,
        },
    }))
}

type Events = Result<Vec<RealtimeEventEnvelope>, NativeAsrError>;

fn is_terminal(envelope: &RealtimeEventEnvelope) -> bool {
    match &envelope.event {
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(e)) => e.is_final,
        RealtimeEvent::Transcript(RealtimeTranscriptEvent::Revision(e)) => e.is_final,
        _ => false,
    }
}

impl JointSession {
    fn ready(&self) -> Result<(), NativeAsrError> {
        if self.failed
            || self
                .cancelled
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Acquire))
        {
            return Err(failure("streaming speaker session stopped"));
        }
        Ok(())
    }

    fn complete(&mut self, result: Events) -> Events {
        let mut events = result?;
        let _cancel = self
            .cancelled
            .as_ref()
            .map(crate::ggml_runtime::InheritedJobCancelGuard::arm);
        let winner = self
            .speakers
            .boundary()
            .inspect_err(|_| self.failed = true)?;
        for envelope in &mut events {
            match &mut envelope.event {
                RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(e))
                    if e.is_final && !e.text.trim().is_empty() =>
                {
                    e.speaker = winner.map(|channel| self.speakers.label(channel))
                }
                RealtimeEvent::Transcript(RealtimeTranscriptEvent::Revision(e))
                    if e.is_final && !e.text.trim().is_empty() =>
                {
                    e.speaker = winner.map(|channel| self.speakers.label(channel))
                }
                _ => {}
            }
        }
        Ok(events)
    }
}

impl NativeAsrSession for JointSession {
    fn session_id(&self) -> &str {
        self.asr.session_id()
    }
    fn set_cancellation_token(&mut self, token: Arc<AtomicBool>) {
        self.cancelled = Some(token.clone());
        self.asr.set_cancellation_token(token);
    }
    fn warm_up(&mut self) -> Result<(), NativeAsrError> {
        self.asr.warm_up()
    }
    fn push_audio(&mut self, frame: RealtimeAudioFrame) -> Events {
        self.ready()?;
        let events = self.asr.push_audio(frame.clone())?;
        let _cancel = self
            .cancelled
            .as_ref()
            .map(crate::ggml_runtime::InheritedJobCancelGuard::arm);
        self.speakers
            .push(&frame)
            .inspect_err(|_| self.failed = true)?;
        Ok(events)
    }
    fn poll_events(&mut self) -> Events {
        self.ready()?;
        self.asr.poll_events()
    }
    fn flush(&mut self) -> Events {
        self.ready()?;
        let events = self.asr.flush()?;
        if !events.iter().any(is_terminal) {
            return Ok(events);
        }
        self.complete(Ok(events))
    }
    fn finalize_utterance(&mut self) -> Events {
        self.ready()?;
        let result = self.asr.finalize_utterance();
        self.complete(result)
    }
    fn split_utterance(&mut self) -> Events {
        self.ready()?;
        let events = self.asr.split_utterance()?;
        // The frame-sync driver keeps its segment open on an empty split.
        if !events.iter().any(is_terminal) {
            return Ok(events);
        }
        self.complete(Ok(events))
    }
    fn finish(&mut self) -> Events {
        self.ready()?;
        let result = self.asr.finish();
        self.complete(result)
    }
    fn close(&mut self) -> Events {
        self.ready()?;
        let result = self.asr.close();
        self.complete(result)
    }
    fn cancel(&mut self) -> Events {
        self.failed = true;
        self.asr.cancel()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(channels: &[usize], n: usize) -> Vec<f32> {
        let mut row = [0.; 8];
        for &channel in channels {
            row[channel] = 0.9;
        }
        row.repeat(n)
    }

    #[test]
    fn overlap_silence_and_ties_do_not_invent_a_single_speaker() {
        let mut activity = Activity::default();
        activity.observe(&scores(&[], 4000));
        activity.observe(&scores(&[3], 4));
        assert_eq!(activity.dominant(), None);
        activity.observe(&scores(&[3], 6));
        assert_eq!(activity.dominant(), Some(3));
        activity.observe(&scores(&[7], 10));
        assert_eq!(activity.dominant(), None);
        activity.observe(&scores(&[7], 1));
        assert_eq!(activity.dominant(), Some(7));
        activity.observe(&scores(&[3, 7], 20));
        assert_eq!(activity.dominant(), None);
    }

    #[test]
    fn digital_silence_advances_the_window_but_retains_context() {
        let length = (1 + BLOCK + LOOKAHEAD) * STRIDE;
        let mut pending = vec![0.; length];
        for index in [0, STRIDE, length - 1] {
            pending[index] = 1. / 32768.;
            assert!(!drain_digital_silence(&mut pending, BLOCK * STRIDE));
            assert_eq!(pending.len(), length);
            pending[index] = 0.;
        }
        assert!(drain_digital_silence(&mut pending, BLOCK * STRIDE));
        assert_eq!(pending.len(), (1 + LOOKAHEAD) * STRIDE);
        assert!(drain_digital_silence(&mut pending, LOOKAHEAD * STRIDE));
        assert_eq!(pending.len(), STRIDE);
    }

    #[test]
    fn interleaved_session_histories_exclude_lookahead_and_bound_the_fifo() {
        let mut first = History::default();
        let mut second = History::default();
        let mut offset = 0;
        for frames in [32, 1, 16, 31, 32, 32, 32, 32, 32, 32, 32, 2, 1, 32] {
            for (session, sign) in [(&mut first, 1.), (&mut second, -1.)] {
                let fresh: Vec<_> = (offset..offset + frames + LOOKAHEAD)
                    .flat_map(|i| std::iter::repeat_n((i + 1) as f32 * sign, 512))
                    .collect();
                let rows = session.embeddings.len() / 512 + frames + LOOKAHEAD;
                session.commit::<SLOTS, RECENT>(
                    &fresh,
                    &scores(&[0], rows * 8),
                    &[0.; 512],
                    frames,
                );
                let end = offset + frames;
                assert_eq!(session.embeddings.len() / 512, end.min(SLOTS + RECENT));
                let n = RECENT.min(end);
                let tail = &session.embeddings[session.embeddings.len() - n * 512..];
                for (i, row) in tail.chunks_exact(512).enumerate() {
                    assert_eq!(row[0], (end - n + i + 1) as f32 * sign);
                }
            }
            offset += frames;
        }
    }
}
