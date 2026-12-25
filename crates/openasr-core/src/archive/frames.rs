//! One bounded capture lane per track. Only the consumer does disk or codec work.
use super::{
    Archive, Invalid, MAX_MS, Recorder, RecordingOptions, StoreResult, Track, label, window,
};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
    mpsc::{Receiver, SyncSender, TryRecvError, TrySendError, sync_channel},
};

#[cfg(test)]
mod tests;

pub const ARCHIVE_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GapKind {
    Silence,
    Device,
    Pause,
    Overflow,
    Clock,
}

impl GapKind {
    fn label(self) -> &'static str {
        match self {
            Self::Silence => "silence",
            Self::Device => "device",
            Self::Pause => "pause",
            Self::Overflow => "overflow",
            Self::Clock => "clock",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gap {
    pub session: String,
    pub track: Track,
    pub start_ms: i64,
    pub end_ms: i64,
    pub kind: GapKind,
}

impl Archive {
    pub fn record_gap(&self, gap: &Gap) -> StoreResult<()> {
        label(&gap.session)?;
        window(gap.start_ms, gap.end_ms)?;
        self.update(|db| {
            db.execute(
                "INSERT OR IGNORE INTO gaps(session,track,start_ms,end_ms,kind) VALUES(?,?,?,?,?)",
                params![
                    gap.session,
                    gap.track.label(),
                    gap.start_ms,
                    gap.end_ms,
                    gap.kind.label()
                ],
            )?;
            Ok(())
        })
    }

    /// Return the first 1000 intervals intersecting the half-open UTC window.
    pub fn gaps(&self, start_ms: i64, end_ms: i64) -> StoreResult<Vec<Gap>> {
        self.gaps_page(start_ms, end_ms, 1000, 0)
    }

    /// Page whole intervals in timeline order, with a zero-based row offset.
    pub fn gaps_page(
        &self,
        start_ms: i64,
        end_ms: i64,
        limit: u32,
        offset: u32,
    ) -> StoreResult<Vec<Gap>> {
        window(start_ms, end_ms)?;
        if !(1..=1000).contains(&limit) {
            return Err(Invalid("limit"));
        }
        let db = self.connect(false)?;
        let mut stmt = db.prepare(
            "SELECT session,track,start_ms,end_ms,kind FROM gaps
             WHERE start_ms<?2 AND end_ms>?1 ORDER BY start_ms,end_ms,rowid LIMIT ?3 OFFSET ?4",
        )?;
        let mut rows = stmt.query(params![start_ms, end_ms, limit, offset])?;
        let mut gaps = Vec::new();
        while let Some(row) = rows.next()? {
            let gap = Gap {
                session: row.get(0)?,
                track: match row.get::<_, String>(1)?.as_str() {
                    "mic" => Track::Mic,
                    "system" => Track::System,
                    _ => return Err(Invalid("gap track")),
                },
                start_ms: row.get(2)?,
                end_ms: row.get(3)?,
                kind: match row.get::<_, String>(4)?.as_str() {
                    "silence" => GapKind::Silence,
                    "device" => GapKind::Device,
                    "pause" => GapKind::Pause,
                    "overflow" => GapKind::Overflow,
                    "clock" => GapKind::Clock,
                    _ => return Err(Invalid("gap kind")),
                },
            };
            label(&gap.session)?;
            window(gap.start_ms, gap.end_ms)?;
            gaps.push(gap);
        }
        Ok(gaps)
    }
}

/// Borrowed only for the duration of `try_frame`. Sequence includes drops.
/// `monotonic_ms` is elapsed time from `utc_anchor_ms`, not a wall-clock read.
pub struct FrameView<'a> {
    pub session: &'a str,
    pub track: Track,
    pub sequence: u64,
    pub monotonic_ms: u64,
    pub utc_anchor_ms: i64,
    pub offset_minutes: i32,
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub sample_count: usize,
    pub discontinuity: Option<GapKind>,
    /// Signed 16-bit mono, native byte order.
    pub pcm: &'a [i16; 320],
}

/// Optional trusted local observer, called before VAD on the worker. Must not
/// block, retain PCM or perform I/O. Return false to skip a busy observation.
/// Clear all ephemeral state on `clear`; there is no replay interface.
pub trait FrameTap: Send {
    fn try_frame(&mut self, frame: FrameView<'_>) -> bool;
    fn clear(&mut self);
}

#[derive(Clone, Copy)]
struct Loss {
    start: i64,
    end: i64,
    before: Option<GapKind>,
}

// Keep distinct outages even if the queue remains full across reconnects.
// Never silently reclassify an unbounded number of device gaps as overflow.
#[derive(Default)]
struct Losses([Option<Loss>; 8]);

impl Losses {
    fn push(&mut self, start: i64, end: i64, before: Option<GapKind>) -> StoreResult<()> {
        for slot in &mut self.0 {
            match slot {
                Some(loss) if loss.end == start => {
                    loss.end = end;
                    return Ok(());
                }
                None => {
                    *slot = Some(Loss { start, end, before });
                    return Ok(());
                }
                _ => {}
            }
        }
        Err(Invalid("frame gap capacity exhausted"))
    }
}

struct Frame {
    sequence: u64,
    start: i64,
    discontinuity: Option<GapKind>,
    losses: Losses,
    pcm: [i16; 320],
}

/// Single producer. Never waits for the consumer and never allocates in push.
pub struct FrameInput {
    sender: SyncSender<Frame>,
    pending: Arc<AtomicUsize>,
    capacity: usize,
    origin: i64,
    next: Option<i64>,
    losses: Losses,
    dropped: u64,
    sequence: u64,
    high_water: usize,
}

impl FrameInput {
    pub fn high_water(&self) -> usize {
        self.high_water
    }

    pub fn dropped_frames(&self) -> u64 {
        self.dropped
    }

    /// `first_sample` is a monotonic 16 kHz position from the shared UTC
    /// anchor, aligned to milliseconds. Advance it even after `Ok(false)`.
    /// If eight separate loss runs are pending, a further disjoint drop
    /// returns an error: stop capture and finish the lane.
    /// Rebase a reset device counter before pushing; never rewind the lane.
    pub fn try_push(
        &mut self,
        first_sample: u64,
        pcm: &[i16; 320],
        discontinuity: Option<GapKind>,
    ) -> StoreResult<bool> {
        if !first_sample.is_multiple_of(16)
            || matches!(discontinuity, Some(GapKind::Overflow | GapKind::Silence))
        {
            return Err(Invalid("frame metadata"));
        }
        let start = self
            .origin
            .checked_add((first_sample / 16) as i64)
            .ok_or(Invalid("frame time"))?;
        if start > MAX_MS - 20 || self.next.is_some_and(|n| start < n) {
            return Err(Invalid("frame time"));
        }
        let end = start + 20;
        let frame = Frame {
            sequence: self.sequence,
            start,
            discontinuity,
            losses: std::mem::take(&mut self.losses),
            pcm: *pcm,
        };
        // Reserve the telemetry slot before publication: a fast receiver can
        // dequeue before try_send returns. Only the channel decides fullness.
        let depth = self.pending.fetch_add(1, Ordering::Relaxed) + 1;
        match self.sender.try_send(frame) {
            Ok(()) => {
                self.high_water = self.high_water.max(depth.min(self.capacity));
                self.sequence += 1;
                self.next = Some(end);
                return Ok(true);
            }
            Err(error) => {
                self.pending.fetch_sub(1, Ordering::Relaxed);
                match error {
                    TrySendError::Disconnected(_) => return Err(Invalid("closed frame lane")),
                    TrySendError::Full(frame) => {
                        self.high_water = self.capacity;
                        self.losses = frame.losses;
                    }
                }
            }
        }
        self.losses.push(start, end, discontinuity)?;
        self.next = Some(end);
        self.dropped += 1;
        self.sequence += 1;
        Ok(false)
    }
}

pub struct FrameWorker {
    receiver: Option<Receiver<Frame>>,
    pending: Arc<AtomicUsize>,
    capacity: usize,
    archive: Archive,
    options: RecordingOptions,
    next: i64,
    origin: i64,
    recorder: Option<Recorder>,
    tap: Option<Box<dyn FrameTap>>,
    // Keep deletion excluded across recorder rotations and gap writes.
    _guard: std::fs::File,
}

impl FrameWorker {
    /// Use the same options.start_ms for both tracks. Capacity is in 20 ms
    /// frames (up to five seconds); no frame history is kept after dispatch.
    pub fn new(
        archive: Archive,
        options: RecordingOptions,
        capacity: usize,
        tap: Option<Box<dyn FrameTap>>,
    ) -> StoreResult<(FrameInput, Self)> {
        if !(1..=250).contains(&capacity) {
            return Err(Invalid("frame capacity"));
        }
        let guard = archive.recording_guard()?;
        let recorder = Recorder::new(archive.clone(), options.clone())?;
        let (sender, receiver) = sync_channel(capacity);
        let pending = Arc::new(AtomicUsize::new(0));
        let next = options.start_ms;
        Ok((
            FrameInput {
                sender,
                pending: pending.clone(),
                capacity,
                origin: next,
                next: None,
                losses: Losses::default(),
                dropped: 0,
                sequence: 0,
                high_water: 0,
            },
            Self {
                receiver: Some(receiver),
                pending,
                capacity,
                archive,
                options,
                next,
                origin: next,
                recorder: Some(recorder),
                tap,
                _guard: guard,
            },
        ))
    }

    fn seal(&mut self) -> StoreResult<()> {
        if let Some(recorder) = self.recorder.take() {
            recorder.finish()?;
        }
        Ok(())
    }

    fn gap(&mut self, end: i64, kind: GapKind) -> StoreResult<()> {
        self.seal()?;
        if self.next < end {
            self.archive.record_gap(&Gap {
                session: self.options.session.clone(),
                track: self.options.track,
                start_ms: self.next,
                end_ms: end,
                kind,
            })?;
            self.next = end;
        }
        Ok(())
    }

    fn record_loss(&mut self, loss: Loss) -> StoreResult<()> {
        if self.next < loss.start {
            self.gap(loss.start, loss.before.unwrap_or(GapKind::Device))?;
        }
        self.gap(loss.end, GapKind::Overflow)
    }

    fn dispatch(&mut self, frame: Frame) -> StoreResult<()> {
        let overflow = frame.losses.0[0].is_some();
        for loss in frame.losses.0.into_iter().flatten() {
            self.record_loss(loss)?;
        }
        let discontinuity = frame
            .discontinuity
            .or_else(|| (frame.start != self.next).then_some(GapKind::Device))
            .or_else(|| overflow.then_some(GapKind::Overflow));
        if frame.start != self.next || frame.discontinuity.is_some() {
            self.gap(frame.start, frame.discontinuity.unwrap_or(GapKind::Device))?;
        }
        if self.recorder.is_none() {
            self.options.start_ms = frame.start;
            self.recorder = Some(Recorder::new(self.archive.clone(), self.options.clone())?);
        }
        if let Some(tap) = &mut self.tap {
            let _ = tap.try_frame(FrameView {
                session: &self.options.session,
                track: self.options.track,
                sequence: frame.sequence,
                monotonic_ms: (frame.start - self.origin) as u64,
                utc_anchor_ms: self.origin,
                offset_minutes: self.options.offset_minutes,
                sample_rate_hz: 16000,
                channels: 1,
                sample_count: frame.pcm.len(),
                discontinuity,
                pcm: &frame.pcm,
            });
        }
        self.recorder
            .as_mut()
            .ok_or(Invalid("missing recorder"))?
            .push(&frame.pcm)?;
        self.next = frame.start + 20;
        Ok(())
    }

    fn try_receive(&self) -> StoreResult<Option<Frame>> {
        let receiver = self.receiver.as_ref().ok_or(Invalid("closed frame lane"))?;
        match receiver.try_recv() {
            Ok(frame) => {
                self.pending.fetch_sub(1, Ordering::Relaxed);
                Ok(Some(frame))
            }
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => Ok(None),
        }
    }

    /// Process at most one capacity per call. On error the lane is invalidated.
    pub fn drain(&mut self) -> StoreResult<usize> {
        self.drain_while(|| true)
    }

    /// Like [`Self::drain`], but check authorization before each dequeue attempt.
    /// A frame admitted by a `true` result may finish dispatch after revocation.
    /// On `false`, return the number dispatched without dequeuing another frame.
    /// Call [`Self::clear`] on revocation to discard queued audio and clear the tap.
    pub fn drain_while(&mut self, mut authorized: impl FnMut() -> bool) -> StoreResult<usize> {
        for count in 0..self.capacity {
            if !authorized() {
                return Ok(count);
            }
            let Some(frame) = self.try_receive()? else {
                return Ok(count);
            };
            if let Err(error) = self.dispatch(frame) {
                self.invalidate();
                return Err(error);
            }
        }
        Ok(self.capacity)
    }

    fn clear_tap(&mut self) {
        if let Some(mut tap) = self.tap.take() {
            tap.clear();
        }
    }

    fn invalidate(&mut self) {
        // Dropping the sole receiver discards queued audio and disconnects
        // the input, including on a dispatch error while the worker lives.
        self.receiver = None;
        self.clear_tap();
    }

    /// Stop the producer first. Disconnect the tap before draining authorized
    /// audio. Finish both tracks before deletion, pause or session replacement.
    pub fn finish(mut self, input: FrameInput) -> StoreResult<()> {
        if !Arc::ptr_eq(&input.pending, &self.pending) {
            return Err(Invalid("wrong frame input"));
        }
        self.clear_tap();
        self.drain()?;
        for loss in input.losses.0.into_iter().flatten() {
            self.record_loss(loss)?;
        }
        self.seal()
    }

    /// Revoke: invalidate the input, discard queued frames and seal only audio
    /// already dispatched. Resume with a fresh pair, never an old input.
    pub fn clear(mut self) -> StoreResult<()> {
        self.invalidate();
        self.seal()
    }
}

impl Drop for FrameWorker {
    fn drop(&mut self) {
        self.invalidate();
    }
}
