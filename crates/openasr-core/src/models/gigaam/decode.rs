//! Graph-independent GigaAM dual-head greedy decoding state.
//!
//! Each head owns its tokenizer and blank; no tokenizer or model graph is
//! constructed here. Finalizing a stream consumes its state, while reset is
//! achieved by constructing a new state with the same head configuration.
//! Graph integration must validate each head's class count and tokenizer: the
//! upstream blank is the tokenizer length, and predictor initialization uses a
//! zero input (not an embedded token). Tokenizer decoding and encoder lengths
//! remain the caller's responsibility. Empty CTC streams are handled here
//! because the shared decoder intentionally rejects zero frames.

use super::history::{self, RnntHistory};
#[cfg(test)]
use crate::models::ctc_greedy_decode::CtcGreedyDecodeResult;
use crate::models::ctc_greedy_decode::{
    CtcGreedyDecodeConfig, CtcGreedyDecodeError, IncrementalCtcGreedyDecoder,
};
use crate::models::system_memory_owner::SystemMemoryOwner;

pub(crate) const RNNT_MAX_SYMBOLS_PER_FRAME: usize = 10;

/// The tokenizer is kept with the corresponding head, not shared between heads.
pub(crate) struct CtcHead<T> {
    decoder: SystemMemoryOwner<IncrementalCtcGreedyDecoder>,
    tokenizer: T,
    has_frames: bool,
}

impl<T> CtcHead<T> {
    pub(crate) fn new(
        blank: u32,
        vocab_size: usize,
        tokenizer: T,
    ) -> Result<Self, CtcGreedyDecodeError> {
        Ok(Self {
            decoder: SystemMemoryOwner::without_allocation(IncrementalCtcGreedyDecoder::new(
                CtcGreedyDecodeConfig {
                    blank_token_id: blank,
                    vocab_size,
                    phrase_biases: Vec::new(),
                },
            )?),
            tokenizer,
            has_frames: false,
        })
    }

    pub(super) fn reserve_frames(&mut self, additional: usize) -> Result<(), String> {
        let needed = self
            .decoder
            .committed_token_ids()
            .len()
            .checked_add(usize::from(self.decoder.open_emission().is_some()))
            .and_then(|n| n.checked_add(additional))
            .ok_or("CTC history overflow")?;
        history::reserve(&mut self.decoder, needed)
    }

    pub(crate) fn append_frame(&mut self, logits: &[f32]) -> Result<(), String> {
        self.reserve_frames(1)?;
        self.decoder
            .append_frame(logits)
            .map_err(|e| e.to_string())?;
        self.has_frames = true;
        Ok(())
    }

    pub(super) fn emissions(&self) -> super::publication::Emissions<'_, T> {
        super::publication::Emissions {
            tokenizer: &self.tokenizer,
            closed: self.decoder.committed_token_ids(),
            open: self.decoder.open_emission().map(|(id, _)| id),
            frames: super::publication::Frames::Ctc {
                closed: self.decoder.committed_token_spans(),
                open: self.decoder.open_emission().map(|(_, start)| start),
            },
            frame_count: self.decoder.processed_frame_count(),
        }
    }

    #[cfg(test)]
    pub(crate) fn finish(
        self,
        decode: impl Fn(&T, &[u32]) -> Result<String, String>,
    ) -> Result<CtcGreedyDecodeResult, CtcGreedyDecodeError> {
        let Self {
            decoder,
            tokenizer,
            has_frames,
        } = self;
        if !has_frames {
            return Ok(CtcGreedyDecodeResult {
                token_ids: Vec::new(),
                token_spans: Vec::new(),
                frame_count: 0,
                text: String::new(),
            });
        }
        (*decoder).clone().finish(|ids| decode(&tokenizer, ids))
    }
}

/// Prediction and candidate hidden state are cached across blank frames. The
/// committed hidden state changes only when a non-blank selection is emitted.
pub(crate) struct RnntHead<T, H, P> {
    pub(crate) tokenizer: T,
    blank: u32,
    pub(crate) previous: Option<u32>,
    pub(crate) hidden: Option<H>,
    pub(crate) prediction: Option<(P, H)>,
    history: SystemMemoryOwner<RnntHistory>,
    frame: usize,
    repeats: usize,
    row_width: Option<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RnntSelectionError {
    EmptyLogits,
    BlankOutOfRange,
    NonFiniteLogits,
    RowWidthMismatch,
    TokenIdOverflow,
    FrameOverflow,
    MissingPrediction,
    Admission(String),
}

impl<T, H, P> RnntHead<T, H, P> {
    pub(crate) fn new(blank: u32, tokenizer: T) -> Self {
        Self {
            tokenizer,
            blank,
            previous: None,
            hidden: None,
            prediction: None,
            history: SystemMemoryOwner::without_allocation(RnntHistory::default()),
            frame: 0,
            repeats: 0,
            row_width: None,
        }
    }

    pub(super) fn reserve_frames(&mut self, additional: usize) -> Result<(), String> {
        let needed = additional
            .checked_mul(RNNT_MAX_SYMBOLS_PER_FRAME)
            .and_then(|n| self.history.tokens.len().checked_add(n))
            .ok_or("RNNT history overflow")?;
        history::reserve(&mut self.history, needed)
    }

    /// Apply one joiner row. Returns whether the encoder frame advanced.
    /// The caller must populate `prediction` before supplying a row; there is
    /// intentionally no graph or predictor implementation in this module.
    pub(crate) fn select(&mut self, logits: &[f32]) -> Result<bool, RnntSelectionError> {
        if logits.is_empty() {
            return Err(RnntSelectionError::EmptyLogits);
        }
        if self.blank as usize >= logits.len() {
            return Err(RnntSelectionError::BlankOutOfRange);
        }
        if self.row_width.is_some_and(|width| width != logits.len()) {
            return Err(RnntSelectionError::RowWidthMismatch);
        }
        let mut best = 0;
        for (index, &value) in logits.iter().enumerate() {
            if !value.is_finite() {
                return Err(RnntSelectionError::NonFiniteLogits);
            }
            // torch.argmax chooses the first equal maximum.
            if value > logits[best] {
                best = index;
            }
        }
        if self.prediction.is_none() {
            return Err(RnntSelectionError::MissingPrediction);
        }
        let token = u32::try_from(best).map_err(|_| RnntSelectionError::TokenIdOverflow)?;
        let advances = token == self.blank || self.repeats + 1 == RNNT_MAX_SYMBOLS_PER_FRAME;
        let next_frame = if advances {
            Some(
                self.frame
                    .checked_add(1)
                    .ok_or(RnntSelectionError::FrameOverflow)?,
            )
        } else {
            None
        };
        if token != self.blank {
            let needed = self
                .history
                .tokens
                .len()
                .checked_add(1)
                .ok_or(RnntSelectionError::FrameOverflow)?;
            history::reserve(&mut self.history, needed).map_err(RnntSelectionError::Admission)?;
            // A selection without its predictor result cannot be committed.
            let (_, hidden) = self
                .prediction
                .take()
                .ok_or(RnntSelectionError::MissingPrediction)?;
            self.hidden = Some(hidden);
            self.previous = Some(token);
            self.history.tokens.push(token);
            self.history.frames.push(self.frame);
            self.repeats += 1;
        }
        self.row_width = Some(logits.len());
        if let Some(frame) = next_frame {
            self.frame = frame;
            self.repeats = 0;
        }
        Ok(advances)
    }

    pub(super) fn emissions(&self) -> super::publication::Emissions<'_, T> {
        super::publication::Emissions {
            tokenizer: &self.tokenizer,
            closed: &self.history.tokens,
            frames: super::publication::Frames::Rnnt(&self.history.frames),
            frame_count: self.frame,
            open: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn finish(
        self,
        decode: impl FnOnce(&T, &[u32]) -> Result<String, String>,
    ) -> Result<(String, Vec<u32>, Vec<usize>), String> {
        let text = decode(&self.tokenizer, &self.history.tokens)?;
        Ok((
            text,
            self.history.tokens.clone(),
            self.history.frames.clone(),
        ))
    }
}

/// Explicitly separate head instances even when their tokenizer types agree.
pub(crate) struct DualHeads<H> {
    pub(crate) raw: H,
    pub(crate) e2e: H,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(prefix: &&str, ids: &[u32]) -> Result<String, String> {
        Ok(format!("{prefix}:{ids:?}"))
    }

    #[test]
    fn ctc_empty_stream_returns_empty_even_after_rejected_frame() {
        let mut head = CtcHead::new(2, 3, "raw").unwrap();
        assert!(head.append_frame(&[1.0]).is_err());
        let result = head
            .finish(|_, _| panic!("empty stream must not decode"))
            .unwrap();
        assert_eq!(result.text, "");
        assert!(result.token_ids.is_empty());
        assert!(result.token_spans.is_empty());
        assert_eq!(result.frame_count, 0);
    }

    #[test]
    fn ctc_chunks_ties_finish_and_head_isolation() {
        let mut heads = DualHeads {
            raw: CtcHead::new(2, 3, "raw").unwrap(),
            e2e: CtcHead::new(1, 3, "e2e").unwrap(),
        };
        for row in [
            &[0., 2., 0.][..],
            &[0., 2., 0.],
            &[0., 0., 2.],
            &[0., 2., 0.],
        ] {
            heads.raw.append_frame(row).unwrap();
        }
        heads.e2e.append_frame(&[2., 2., 0.]).unwrap();
        assert_eq!(heads.raw.finish(text).unwrap().text, "raw:[1, 1]");
        assert_eq!(heads.e2e.finish(text).unwrap().text, "e2e:[0]");
        let mut reset = CtcHead::new(2, 3, "raw").unwrap();
        reset.append_frame(&[0., 2., 0.]).unwrap();
        assert_eq!(reset.finish(text).unwrap().token_ids, vec![1]);
    }

    #[test]
    fn rnnt_blank_preserves_prediction_and_hidden_then_nonblank_commits() {
        let mut h = RnntHead::new(2, "raw");
        h.hidden = Some(3);
        h.prediction = Some((8, 4));
        assert_eq!(h.select(&[0., 0., 1.]), Ok(true));
        assert_eq!(h.hidden, Some(3));
        assert_eq!(h.prediction, Some((8, 4)));
        assert_eq!(h.select(&[1., 1., 0.]), Ok(false));
        assert_eq!(h.previous, Some(0));
        assert_eq!(h.hidden, Some(4));
        assert_eq!(h.prediction, None);
        assert_eq!(h.history.frames, vec![1]);
        assert_eq!(
            h.select(&[0., 0., 1.]),
            Err(RnntSelectionError::MissingPrediction)
        );
    }

    #[test]
    fn rnnt_limit_dual_heads_and_reset() {
        let mut heads = DualHeads {
            raw: RnntHead::new(2, "raw"),
            e2e: RnntHead::new(0, "e2e"),
        };
        for i in 0..10 {
            heads.raw.prediction = Some(((), i));
            assert_eq!(heads.raw.select(&[0., 1., 0.]), Ok(i == 9));
        }
        heads.raw.prediction = Some(((), 10));
        heads.raw.select(&[0., 1., 0.]).unwrap();
        heads.e2e.prediction = Some(((), 7));
        heads.e2e.select(&[0., 1., 0.]).unwrap();
        assert_eq!(heads.raw.history.frames, [vec![0; 10], vec![1]].concat());
        assert_eq!(heads.e2e.finish(text).unwrap().0, "e2e:[1]");
        assert_eq!(heads.raw.finish(text).unwrap().1.len(), 11);
        let reset: RnntHead<_, i32, ()> = RnntHead::new(2, "raw");
        assert_eq!(reset.finish(text).unwrap().1, Vec::<u32>::new());
    }

    #[test]
    fn rnnt_rejects_changed_row_width_without_mutation() {
        let mut h = RnntHead::new(2, "raw");
        h.prediction = Some(((), 4));
        h.select(&[0., 0., 1.]).unwrap();
        assert_eq!(
            h.select(&[0., 0., 0., 1.]),
            Err(RnntSelectionError::RowWidthMismatch)
        );
        assert_eq!(h.prediction, Some(((), 4)));
        assert_eq!(h.frame, 1);
    }

    #[test]
    fn rnnt_rejects_bad_rows_without_mutation() {
        let mut h: RnntHead<_, i32, ()> = RnntHead::new(2, "raw");
        h.prediction = Some(((), 4));
        assert_eq!(h.select(&[]), Err(RnntSelectionError::EmptyLogits));
        assert_eq!(h.select(&[1.]), Err(RnntSelectionError::BlankOutOfRange));
        assert_eq!(
            h.select(&[0., f32::NAN, 1.]),
            Err(RnntSelectionError::NonFiniteLogits)
        );
        assert_eq!(h.prediction, Some(((), 4)));
        assert!(h.history.tokens.is_empty());
    }
}
