//! Streaming mono 16 kHz capture. All positions are counted from the first
//! input sample, including silence suppressed by the speech gate.
mod ogg;
mod opus;
#[cfg(test)]
mod tests;

use super::{Archive, ArchiveError, AudioFile, Track};
use ogg::Stream;
use opus::Encoder;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const FRAME: usize = 320;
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
            slice_seconds: 600,
            padding_ms: 500,
        }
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
}

impl Recorder {
    pub fn new(archive: Archive, options: RecordingOptions) -> Result<Self> {
        if !(16..=24).contains(&options.bitrate_kbps)
            || !(500..=1000).contains(&options.padding_ms)
            || !(1..=86400).contains(&options.slice_seconds)
            || (options.dtx && !options.continuous)
        {
            return Err(ArchiveError::Invalid("invalid recording options"));
        }
        let detector = if options.continuous {
            None
        } else {
            // Reuse libopus's adaptive voice analysis, not an RMS threshold.
            // This encoder never writes audio: keep its history across cuts and
            // prime its 10-frame inactivity counter before the first input.
            let mut detector = Encoder::detector()?;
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
        })
    }

    /// Accept arbitrary block boundaries. After an error, drop this recorder;
    /// only pages already persisted are eligible for recovery.
    pub fn push(&mut self, mut pcm: &[i16]) -> Result<()> {
        if self.failed {
            return Err(ArchiveError::Invalid("recording already failed"));
        }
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
        self.close()
    }

    fn process(&mut self, valid: usize) -> Result<()> {
        if let Some(detector) = &mut self.detector {
            let padding = self.options.padding_ms.div_ceil(20);
            if detector.speech(&self.partial)? {
                // GET_IN_DTX first reports inactivity on the tenth quiet
                // frame. Nine quiet frames are already included as active.
                self.tail_frames = padding - 9;
                while let Some(frame) = self.history.pop_front() {
                    self.write_frame(frame, FRAME)?;
                }
            } else if self.tail_frames == 0 {
                if self.history.len() == padding as usize {
                    self.history.pop_front();
                    self.advance(FRAME)?;
                }
                self.history.push_back(self.partial);
                return Ok(());
            } else {
                self.tail_frames -= 1;
            }
        }
        self.write_frame(self.partial, valid)?;
        if !self.options.continuous && self.tail_frames == 0 {
            self.close()?;
        }
        Ok(())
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
            let encoder = Encoder::new(o.bitrate_kbps, o.dtx)?;
            let file =
                self.archive
                    .begin_audio(&o.session, o.track, self.time()?, o.offset_minutes)?;
            self.stream = Some(Stream::new(file, encoder)?);
        }
        if let Some(stream) = &mut self.stream {
            stream.push(&frame, valid)?;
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
