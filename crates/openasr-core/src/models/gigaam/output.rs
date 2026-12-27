//! GigaAM v4 times words by emission onsets, not CTC run durations.
use std::ops::Range;

use super::publication::{Emissions, Frames};
use super::tokenizer::HeadTokenizer;
use crate::api::backend::WordTimestamp;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryCapacity,
    SystemMemoryOwner,
};

#[derive(Clone, Copy)]
pub(super) enum Clock {
    Offline {
        samples: usize,
    },
    /// Cumulative samples, excluding flush padding.
    Streaming {
        samples: usize,
    },
}

pub(super) struct HeadOutput {
    pub text: SystemMemoryOwner<String>,
    pub words: SystemMemoryOwner<Vec<WordTimestamp>>,
}

impl<T: HeadTokenizer> Emissions<'_, T> {
    fn piece_at(&self, index: usize) -> Result<&str, String> {
        let id = if index == self.closed.len() {
            self.open
        } else {
            self.closed.get(index).copied()
        }
        .ok_or("missing GigaAM token")?;
        self.tokenizer
            .piece(id)
            .map_err(|e| format!("invalid GigaAM token: {e:?}"))
    }

    fn onset(&self, index: usize) -> Result<usize, String> {
        match &self.frames {
            Frames::Rnnt(frames) => frames.get(index).copied(),
            Frames::Ctc { open, .. } if index == self.closed.len() => *open,
            Frames::Ctc { closed, .. } => closed.get(index).map(|span| span.start_frame),
        }
        .filter(|&frame| frame < self.frame_count)
        .ok_or_else(|| "invalid GigaAM emission frame".into())
    }

    // A standalone marker contributes its frame even though its surface is
    // empty. IdToPiece (including literal <unk>) differs from decoded text.
    fn visit_words(
        &self,
        range: Range<usize>,
        mut visit: impl FnMut(Range<usize>, usize) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut start = range.start;
        let mut bytes = 0usize;
        for i in range.clone() {
            let piece = self.piece_at(i)?;
            if piece == " " || piece.starts_with('▁') {
                if bytes != 0 {
                    visit(start..i, bytes)?;
                }
                bytes = 0;
                start = i;
                if piece == " " {
                    start += 1;
                    continue;
                }
            }
            bytes = bytes
                .checked_add(piece.strip_prefix('▁').unwrap_or(piece).len())
                .ok_or("GigaAM word overflow")?;
        }
        if bytes != 0 {
            visit(start..range.end, bytes)?;
        }
        Ok(())
    }

    pub(super) fn words(
        &self,
        range: Range<usize>,
        clock: Clock,
        final_packet: bool,
    ) -> Result<SystemMemoryOwner<Vec<WordTimestamp>>, String> {
        let mut count = 0usize;
        let mut requested = SystemMemoryCapacity::default();
        self.visit_words(range.clone(), |_, bytes| {
            count += 1;
            requested.add_usize(size_of::<WordTimestamp>(), "GigaAM word")?;
            requested.add_usize(bytes, "GigaAM word surface")
        })?;
        if count == 0 {
            return Ok(SystemMemoryOwner::without_allocation(Vec::new()));
        }
        if self.frame_count == 0 {
            return Err("missing GigaAM encoder frames".into());
        }
        let (shift, limit) = match clock {
            Clock::Offline { samples } => (
                samples as f64 / 16000.0 / self.frame_count as f64,
                f64::INFINITY,
            ),
            // The encoder subsamples 160-sample hops by four. Only newly
            // flushed words are clamped to the real input duration.
            Clock::Streaming { samples } => (
                0.04,
                if final_packet {
                    samples as f64 / 16000.0
                } else {
                    f64::INFINITY
                },
            ),
        };
        // A nearest-f32 cast can cross the sample boundary even after the
        // f64 clamp. Cap both endpoints, but only after validating the original
        // interval below so a start beyond the input still fails closed.
        let mut published_limit = limit as f32;
        if f64::from(published_limit) > limit {
            published_limit = published_limit.next_down();
        }
        let bytes = requested.finish();
        let quote = SystemMemoryAllocationQuote::new("gigaam.decode.words", bytes, bytes)
            .map_err(|e| e.to_string())?;
        SystemMemoryOwner::try_allocate(quote, || {
            let mut words = Vec::new();
            words.try_reserve_exact(count).map_err(|e| e.to_string())?;
            let mut actual = SystemMemoryCapacity::default();
            actual.add_vec(&words, "GigaAM words")?;
            self.visit_words(range, |indices, bytes| {
                let start = self.onset(indices.start)? as f64 * shift;
                let end = ((self.onset(indices.end - 1)? + 1) as f64 * shift).min(limit);
                if end < start {
                    return Err("invalid GigaAM word interval".into());
                }
                let mut word = String::new();
                word.try_reserve_exact(bytes).map_err(|e| e.to_string())?;
                for i in indices {
                    let piece = self.piece_at(i)?;
                    word.push_str(piece.strip_prefix('▁').unwrap_or(piece));
                }
                let trimmed = word.trim();
                if !trimmed.is_empty() {
                    let leading = word.len() - word.trim_start().len();
                    word.truncate(leading + trimmed.len());
                    word.drain(..leading);
                    actual.add_string(&word, "GigaAM word surface")?;
                    words.push(WordTimestamp {
                        word,
                        start: (start as f32).min(published_limit),
                        end: (end as f32).min(published_limit),
                        confidence: None,
                    });
                }
                Ok(())
            })?;
            let bytes = actual.finish();
            Ok(SystemMemoryAllocationOutcome::new(words, bytes, bytes))
        })
        .map_err(|e| e.to_string())
    }
}
