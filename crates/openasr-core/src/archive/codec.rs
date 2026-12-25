//! Streaming mono 16 kHz capture. All positions are counted from the first
//! input sample, including silence suppressed by the speech gate.
mod ogg;
mod opus;
#[cfg(test)]
mod tests;

use super::{Archive, ArchiveError, AudioFile, Gap, GapKind, Track};
use ogg::Stream;
pub(super) use ogg::{header_only, validated_sample_count};
use opus::Encoder;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MAX_SECONDS: u32 = 300;
const FRAME: usize = 320;
const SILENCE_CHECKPOINT_MS: i64 = 10_000;
type Result<T> = std::result::Result<T, ArchiveError>;

pub(super) fn recover(file: &mut std::fs::File) -> Result<u64> {
    ogg::recover(file)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordingOptions {
    pub session: String,
    pub track: Track,
    pub start_ms: i64,
    pub offset_minutes: i32,
    pub bitrate_kbps: u32,
    pub continuous: bool,
    pub dtx: bool,
    pub slice_seconds: u32,
    pub padding_ms: u32,
}

impl Default for RecordingOptions {
    fn default() -> Self {
        Self {
            session: "default".into(),
            track: Track::Mic,
            start_ms: 0,
            offset_minutes: 0,
            bitrate_kbps: 20,
            continuous: false,
            dtx: false,
            slice_seconds: 120,
            padding_ms: 1500,
        }
    }
}

impl RecordingOptions {
    /// The default 20 kbps voice-gated archive profile: neither continuous
    /// capture nor Opus DTX. Only this profile reduces both detector and
    /// storage encoder complexity; every other mode keeps libopus defaults.
    fn uses_fast_vad_profile(&self) -> bool {
        self.bitrate_kbps == 20 && !self.continuous && !self.dtx
    }
}

pub struct Recorder {
    archive: Archive,
    options: RecordingOptions,
    detector: Option<Encoder>,
    history: VecDeque<[i16; FRAME]>,
    tail_frames: u32,
    partial: [i16; FRAME],
    filled: usize,
    cursor: u64,
    slice_frames: u32,
    stream: Option<Stream<AudioFile>>,
    failed: bool,
    accepted: u64,
    gap_start: Option<i64>,
    // Release only after the in-flight file has been dropped.
    _guard: std::fs::File,
}

impl Recorder {
    pub fn new(archive: Archive, options: RecordingOptions) -> Result<Self> {
        super::label(&options.session)?;
        super::window(options.start_ms, super::MAX_MS)?;
        if !matches!(options.bitrate_kbps, 12 | 16..=24)
            || !(-840..=840).contains(&options.offset_minutes)
            || options.start_ms > super::MAX_MS - i64::from(options.slice_seconds) * 1000
            || !(1000..=2000).contains(&options.padding_ms)
            || !(1..=MAX_SECONDS).contains(&options.slice_seconds)
            || (options.dtx && !options.continuous)
        {
            return Err(ArchiveError::Invalid("invalid recording options"));
        }
        let guard = archive.recording_guard()?;
        let detector = if options.continuous {
            None
        } else {
            // Reuse libopus's adaptive voice analysis, not an RMS threshold.
            // This encoder never writes audio: keep its history across cuts and
            // prime its 10-frame inactivity counter before the first input.
            let mut detector = Encoder::detector(options.uses_fast_vad_profile())?;
            for _ in 0..20 {
                detector.speech(&[0; FRAME])?;
            }
            Some(detector)
        };
        Ok(Self {
            archive,
            options,
            detector,
            history: VecDeque::new(),
            tail_frames: 0,
            partial: [0; FRAME],
            filled: 0,
            cursor: 0,
            slice_frames: 0,
            stream: None,
            failed: false,
            accepted: 0,
            gap_start: None,
            _guard: guard,
        })
    }

    /// Accept arbitrary block boundaries. A timestamp limit rejects the
    /// entire block and still permits finish. After other errors drop this recorder;
    /// only pages already persisted are eligible for recovery.
    pub fn push(&mut self, mut pcm: &[i16]) -> Result<()> {
        if self.failed {
            return Err(ArchiveError::Invalid("recording already failed"));
        }
        let limit = (super::MAX_MS - self.options.start_ms) as u64 * 16;
        if pcm.len() as u64 > limit - self.accepted {
            return Err(ArchiveError::Invalid("recording exceeds time range"));
        }
        self.accepted += pcm.len() as u64;
        while !pcm.is_empty() {
            let n = (FRAME - self.filled).min(pcm.len());
            self.partial[self.filled..self.filled + n].copy_from_slice(&pcm[..n]);
            self.filled += n;
            pcm = &pcm[n..];
            if self.filled == FRAME {
                self.failed = true;
                self.process(FRAME)?;
                self.failed = false;
                self.filled = 0;
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if self.failed {
            return Err(ArchiveError::Invalid("recording already failed"));
        }
        if self.filled != 0 {
            self.partial[self.filled..].fill(0);
            self.process(self.filled)?;
        }
        self.close()?;
        if self.cursor < self.accepted {
            let start = self.time()?;
            self.gap_start.get_or_insert(start);
            self.cursor = self.accepted;
        }
        self.flush_gap()
    }

    fn flush_gap(&mut self) -> Result<()> {
        if let Some(start_ms) = self.gap_start.take() {
            self.archive.record_gap(&Gap {
                session: self.options.session.clone(),
                track: self.options.track,
                start_ms,
                end_ms: self.time()?,
                kind: GapKind::Silence,
            })?;
        }
        Ok(())
    }

    fn process(&mut self, valid: usize) -> Result<()> {
        if let Some(detector) = &mut self.detector {
            let padding = self.options.padding_ms.div_ceil(20);
            if detector.speech(&self.partial)? {
                // GET_IN_DTX first reports inactivity on the tenth quiet
                // frame. Nine quiet frames are already included as active.
                self.tail_frames = padding - 9;
                self.flush_gap()?;
                while let Some(frame) = self.history.pop_front() {
                    self.write_frame(frame, FRAME)?;
                }
            } else if self.tail_frames == 0 {
                if self.history.len() == padding as usize {
                    // Until the first eviction, the next pre-roll can still
                    // touch the previous tail. Keep that stream open to merge.
                    self.close()?;
                    let start = self.time()?;
                    let gap_start = *self.gap_start.get_or_insert(start);
                    self.history.pop_front();
                    self.advance(FRAME)?;
                    // Only evicted frames are final. Batch their SQLite writes
                    // without committing the pre-roll needed by the next onset.
                    if self.time()? - gap_start >= SILENCE_CHECKPOINT_MS {
                        self.flush_gap()?;
                    }
                }
                self.history.push_back(self.partial);
                return Ok(());
            } else {
                self.tail_frames -= 1;
            }
        }
        self.write_frame(self.partial, valid)
    }

    fn advance(&mut self, count: usize) -> Result<()> {
        self.cursor = self
            .cursor
            .checked_add(count as u64)
            .ok_or(ArchiveError::Invalid("recording too long"))?;
        Ok(())
    }

    fn time(&self) -> Result<i64> {
        self.options
            .start_ms
            .checked_add(self.cursor.div_ceil(16) as i64)
            .ok_or(ArchiveError::Invalid("recording timestamp overflow"))
    }

    fn write_frame(&mut self, frame: [i16; FRAME], valid: usize) -> Result<()> {
        if self.stream.is_none() {
            let o = &self.options;
            let encoder = Encoder::recording(o.bitrate_kbps, o.dtx, o.uses_fast_vad_profile())?;
            let file =
                self.archive
                    .begin_audio(&o.session, o.track, self.time()?, o.offset_minutes)?;
            self.stream = Some(Stream::new(file, encoder)?);
        }
        if let Some(stream) = &mut self.stream {
            stream.push(&frame, valid)?;
            if stream.at_page_boundary() {
                stream.output_mut().checkpoint()?;
            }
        }
        self.advance(valid)?;
        self.slice_frames += 1;
        if self.slice_frames == self.options.slice_seconds * 50 {
            self.close()?;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<()> {
        if let Some(stream) = self.stream.take() {
            let end = self.time()?;
            stream.finish()?.finish(end)?;
            self.slice_frames = 0;
        }
        Ok(())
    }
}

/// Encode an already selected interval without applying the speech gate again.
pub(super) fn encode_clip(file: &mut AudioFile, pcm: &[i16]) -> Result<()> {
    if !(1..=MAX_SECONDS as usize * 16000).contains(&pcm.len()) {
        return Err(ArchiveError::Invalid("clip duration"));
    }
    let mut stream = Stream::new(file, Encoder::new(20, false)?)?;
    for chunk in pcm.chunks(FRAME) {
        let mut frame = [0; FRAME];
        frame[..chunk.len()].copy_from_slice(chunk);
        stream.push(&frame, chunk.len())?;
        if stream.at_page_boundary() {
            stream.output_mut().checkpoint()?;
        }
    }
    stream.finish()?;
    Ok(())
}

pub(super) fn decode_clip(file: &mut std::fs::File) -> Result<Vec<i16>> {
    ogg::decode_clip(file)
}
