//! Append-only text deltas over immutable RNN-T emissions and CTC run starts.
use super::decode::DualHeads;
use super::output::{Clock, HeadOutput};
use super::tokenizer::{HeadTokenizer, TextCursor};
use crate::models::ctc_greedy_decode::CtcTokenFrameSpan;
use crate::models::system_memory_owner::{
    SystemMemoryAllocationOutcome, SystemMemoryAllocationQuote, SystemMemoryOwner,
};

pub(super) enum Frames<'a> {
    Ctc {
        closed: &'a [CtcTokenFrameSpan],
        open: Option<usize>,
    },
    Rnnt(&'a [usize]),
}

pub(super) struct Emissions<'a, T> {
    pub tokenizer: &'a T,
    pub closed: &'a [u32],
    pub open: Option<u32>,
    pub frames: Frames<'a>,
    pub frame_count: usize,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Published {
    tokens: usize,
    cursor: TextCursor,
}

impl Published {
    fn preview<T: HeadTokenizer>(
        self,
        log: &Emissions<'_, T>,
        completed_words_only: bool,
    ) -> Result<(Self, SystemMemoryOwner<String>), String> {
        // When an open CTC run closes it moves into `closed` at the same
        // index. Its label must not be published a second time.
        let count = log.closed.len() + usize::from(log.open.is_some());
        if self.tokens > count {
            return Err("GigaAM emission history regressed".into());
        }
        let remaining = log.closed[self.tokens.min(log.closed.len())..]
            .iter()
            .copied()
            .chain(log.open.filter(|_| self.tokens <= log.closed.len()));
        let mut publish = 0;
        let mut bytes = 0usize;
        let mut limit = 0;
        for (i, id) in remaining.clone().enumerate() {
            let piece = log
                .tokenizer
                .piece(id)
                .map_err(|e| format!("invalid GigaAM emission: {e:?}"))?;
            if completed_words_only && piece.starts_with('▁') {
                publish = i;
                limit = bytes;
            }
            // For the pinned vocabularies every rendering fits its original
            // UTF-8 surface (including <unk> -> " ⁇ " and ▁ -> space).
            bytes = bytes
                .checked_add(piece.len())
                .ok_or("GigaAM text size overflow")?;
            if !completed_words_only || piece == " " {
                publish = i + 1;
                limit = bytes;
            }
        }
        if publish == 0 {
            return Ok((self, SystemMemoryOwner::without_allocation(String::new())));
        }
        let requested = u64::try_from(limit).map_err(|_| "GigaAM text size overflow")?;
        let quote = SystemMemoryAllocationQuote::new("gigaam.decode.text", requested, requested)
            .map_err(|e| e.to_string())?;
        let mut next = self;
        let output = SystemMemoryOwner::try_allocate(quote, || {
            let mut text = String::new();
            text.try_reserve_exact(limit).map_err(|e| e.to_string())?;
            next.cursor = self
                .cursor
                .advance_into(log.tokenizer, remaining.take(publish), &mut text)
                .map_err(|e| format!("invalid GigaAM text: {e:?}"))?;
            next.tokens += publish;
            let actual = text.capacity() as u64;
            Ok(SystemMemoryAllocationOutcome::new(text, actual, actual))
        })
        .map_err(|e| e.to_string())?;
        Ok((next, output))
    }
}

impl DualHeads<Published> {
    pub(super) fn project<T: HeadTokenizer>(
        &mut self,
        logs: DualHeads<Emissions<'_, T>>,
        clock: Clock,
        word_timestamps: bool,
        final_packet: bool,
    ) -> Result<DualHeads<HeadOutput>, String> {
        if logs.raw.frame_count != logs.e2e.frame_count {
            return Err("GigaAM heads are on different encoder frames".into());
        }
        let preview = |cursor: Published, log: Emissions<'_, T>| {
            let (next, text) = cursor.preview(&log, word_timestamps && !final_packet)?;
            let words = if word_timestamps {
                log.words(cursor.tokens..next.tokens, clock, final_packet)?
            } else {
                SystemMemoryOwner::without_allocation(Vec::new())
            };
            Ok::<_, String>((next, HeadOutput { text, words }))
        };
        let (raw, raw_output) = preview(self.raw, logs.raw)?;
        let (e2e, e2e_output) = preview(self.e2e, logs.e2e)?;
        *self = Self { raw, e2e };
        Ok(DualHeads {
            raw: raw_output,
            e2e: e2e_output,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::decode::CtcHead;
    use super::super::tokenizer::TokenizerError;
    use super::*;
    struct Fixture;
    impl HeadTokenizer for Fixture {
        fn piece(&self, id: u32) -> Result<&str, TokenizerError> {
            ["я", " ", "▁one", "!", "▁two"]
                .get(id as usize)
                .copied()
                .ok_or(TokenizerError::InvalidTokenId(id))
        }
        fn append(&self, id: u32, started: bool, s: &mut String) -> Result<(), TokenizerError> {
            let p = self.piece(id)?;
            if started && p.starts_with('▁') {
                s.push(' ');
            }
            s.push_str(p.trim_start_matches('▁'));
            Ok(())
        }
    }
    fn log(ids: &[u32]) -> Emissions<'_, Fixture> {
        Emissions {
            tokenizer: &Fixture,
            closed: ids,
            frames: Frames::Rnnt(&[0, 1, 2]),
            frame_count: 3,
            open: None,
        }
    }
    #[test]
    fn ctc_publishes_on_first_frame_without_replaying_the_closed_run() {
        let mut head = CtcHead::new(2, 3, Fixture).unwrap();
        let mut cursor = Published::default();
        for (id, expected) in [(0, "я"), (0, ""), (2, ""), (0, "я"), (1, " ")] {
            let mut row = [0.; 3];
            row[id] = 1.;
            head.append_frame(&row).unwrap();
            let (next, delta) = cursor.preview(&head.emissions(), false).unwrap();
            assert_eq!(delta.as_str(), expected);
            cursor = next;
        }
    }
    #[test]
    fn offline_ctc_uses_actual_samples_and_only_run_onsets() {
        let mut head = CtcHead::new(2, 3, Fixture).unwrap();
        for id in [0, 0, 1, 0, 0] {
            let mut row = [0.; 3];
            row[id] = 1.;
            head.append_frame(&row).unwrap();
        }
        let mut cursor = DualHeads {
            raw: Published::default(),
            e2e: Published::default(),
        };
        let logs = || DualHeads {
            raw: head.emissions(),
            e2e: head.emissions(),
        };
        let clock = Clock::Offline { samples: 2800 };
        let mut invalid = logs();
        invalid.e2e.frames = Frames::Ctc {
            closed: &[],
            open: None,
        };
        assert!(cursor.project(invalid, clock, true, true).is_err());
        assert_eq!(cursor.raw, Published::default());
        assert_eq!(cursor.e2e, Published::default());
        let result = cursor.project(logs(), clock, true, true).unwrap();
        assert_eq!(result.raw.text.as_str(), "я я");
        let words = &result.raw.words;
        assert_eq!(words.len(), 2);
        assert_eq!((words[0].start, words[0].end), (0., 0.035));
        assert_eq!((words[1].start, words[1].end), (0.105, 0.14));
        assert_eq!(words[1].confidence, None);
        let repeated = cursor.project(logs(), clock, true, true).unwrap();
        assert!(repeated.raw.words.is_empty());
        assert!(repeated.e2e.text.is_empty());
    }

    #[test]
    fn en_us_0106_final_ctc_and_rnnt_words_stay_inside_the_input() {
        // Rebuild the last word from both schedules: CTC 640 ms and RNN-T
        // 160 ms have different starts but both emit through frame 315.
        let duration = 202240.0_f64 / 16000.0;
        let rounded = duration as f32;
        assert!(f64::from(rounded) > duration);
        let span = CtcTokenFrameSpan {
            token_id: 0,
            start_frame: 244,
            end_frame: 245,
            probability: 1.0,
        };
        let ctc = Emissions {
            tokenizer: &Fixture,
            closed: &[0],
            open: Some(3),
            frames: Frames::Ctc {
                closed: std::slice::from_ref(&span),
                open: Some(315),
            },
            frame_count: 316,
        };
        let rnnt = Emissions {
            frames: Frames::Rnnt(&[252, 315]),
            frame_count: 316,
            ..log(&[2, 3])
        };
        for (emissions, start) in [(ctc, 9.76_f32), (rnnt, 10.08_f32)] {
            let clock = Clock::Streaming { samples: 202240 };
            let words = emissions.words(0..2, clock, true).unwrap();
            assert_eq!(words[0].start, start);
            assert_eq!(words[0].end, rounded.next_down());
            assert!(f64::from(words[0].end) <= duration);
            for (clock, final_packet) in
                [(clock, false), (Clock::Offline { samples: 202240 }, true)]
            {
                assert_eq!(
                    emissions.words(0..2, clock, final_packet).unwrap()[0].end,
                    rounded
                );
            }
        }
    }

    #[test]
    fn streaming_endpoint_is_maximal_and_does_not_mask_invalid_onsets() {
        for samples in [0, 1, 639, 640] {
            let words = log(&[0])
                .words(0..1, Clock::Streaming { samples }, true)
                .unwrap();
            let duration = samples as f64 / 16000.0;
            assert!(f64::from(words[0].end) <= duration);
            assert!(f64::from(words[0].end.next_up()) > duration);
        }
        let logs = || DualHeads {
            raw: Emissions {
                frames: Frames::Rnnt(&[314, 315]),
                frame_count: 317,
                ..log(&[2, 4])
            },
            e2e: Emissions {
                frames: Frames::Rnnt(&[315, 316]),
                frame_count: 317,
                ..log(&[2, 4])
            },
        };
        let mut cursor = DualHeads {
            raw: Published::default(),
            e2e: Published::default(),
        };
        assert!(
            cursor
                .project(logs(), Clock::Streaming { samples: 202239 }, true, true)
                .is_err()
        );
        assert_eq!(cursor.raw, Published::default());
        assert_eq!(cursor.e2e, Published::default());
        let output = cursor
            .project(logs(), Clock::Streaming { samples: 202240 }, true, true)
            .unwrap();
        for head in [output.raw, output.e2e] {
            assert_eq!(head.text.as_str(), "one two");
            assert_eq!(head.words[0].end, head.words[1].start);
            assert!(head.words[1].start <= head.words[1].end);
            assert_eq!(head.words[1].end, 12.64_f32.next_down());
        }
    }

    #[test]
    fn dual_head_failure_does_not_advance_either_cursor_and_flush_is_exact() {
        let mut heads = DualHeads {
            raw: Published::default(),
            e2e: Published::default(),
        };
        assert!(
            heads
                .project(
                    DualHeads {
                        raw: log(&[0, 1]),
                        e2e: log(&[99])
                    },
                    Clock::Streaming { samples: 1920 },
                    true,
                    false
                )
                .is_err()
        );
        assert_eq!(heads.raw, Published::default());
        assert_eq!(heads.e2e, Published::default());
        let logs = || DualHeads {
            raw: log(&[0, 1, 0]),
            e2e: log(&[2, 3, 4]),
        };
        let first = heads
            .project(logs(), Clock::Streaming { samples: 1600 }, true, false)
            .unwrap();
        assert_eq!(first.raw.text.as_str(), "я ");
        assert_eq!(first.e2e.text.as_str(), "one!");
        let last = heads
            .project(logs(), Clock::Streaming { samples: 1600 }, true, true)
            .unwrap();
        assert_eq!(last.raw.text.as_str(), "я");
        assert_eq!(last.e2e.text.as_str(), " two");
        assert_eq!(first.raw.words[0].word, "я");
        assert_eq!(first.raw.words[0].end, 0.04);
        assert_eq!(first.e2e.words[0].word, "one!");
        assert_eq!(first.e2e.words[0].end, 0.08);
        assert_eq!(last.raw.words[0].start, 0.08);
        assert_eq!(last.e2e.words[0].word, "two");
        assert_eq!(last.e2e.words[0].end, 0.1_f32.next_down());
    }
}
