//! 16 kHz PCM windows for the cache-aware Nemotron 3.5 frontend.
//! Only the first STFT is centered. Subsequent windows carry their own
//! left context. Frame offsets therefore advance by the hop, not PCM length.
pub(super) const HOP: usize = 160;
pub(super) const HALF_FFT: usize = 256;
pub(super) const HALF_WINDOW: usize = 200;
const STRIDE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cadence {
    right: usize,
}

impl Cadence {
    pub(crate) fn new(right: usize) -> Option<Self> {
        matches!(right, 0 | 3 | 6 | 13).then_some(Self { right })
    }

    fn frames(self, first: bool) -> usize {
        STRIDE * self.right + if first { 1 } else { STRIDE }
    }

    fn samples(self, first: bool) -> usize {
        let frames = self.frames(first);
        if first {
            (frames - 1) * HOP + HALF_WINDOW
        } else {
            frames * HOP + 2 * HALF_WINDOW
        }
    }
}

pub(crate) struct Window<'a> {
    pub(crate) pcm: &'a [f32],
    pub(crate) first: bool,
    /// Trim the extra centered STFT frame and any trailing flush padding.
    pub(crate) frames: usize,
}

pub(crate) struct Framer {
    cadence: Cadence,
    pending: Vec<f32>,
    first: bool,
    fresh: usize,
}

impl Framer {
    pub(crate) fn new(cadence: Cadence) -> Self {
        Self {
            cadence,
            pending: Vec::with_capacity(cadence.samples(false)),
            first: true,
            fresh: 0,
        }
    }

    /// Keep the next state only after a successful encoder call. A failed
    /// callback can have advanced the cache, so a retry requires a fresh stream.
    pub(crate) fn push<E>(
        mut self,
        mut pcm: &[f32],
        mut emit: impl FnMut(Window<'_>) -> Result<(), E>,
    ) -> Result<Self, E> {
        while !pcm.is_empty() {
            let needed = self.cadence.samples(self.first);
            let take = pcm.len().min(needed - self.pending.len());
            self.pending.extend_from_slice(&pcm[..take]);
            self.fresh += take;
            pcm = &pcm[take..];
            if self.pending.len() != needed {
                break;
            }
            let frames = self.cadence.frames(self.first);
            emit(Window {
                pcm: &self.pending,
                first: self.first,
                frames,
            })?;
            let advance = frames * HOP;
            if self.first && advance < HALF_FFT {
                // Zero lookahead starts the second FFT 96 samples before t=0.
                let pad = HALF_FFT - advance;
                self.pending.resize(needed + pad, 0.0);
                self.pending.copy_within(..needed, pad);
                self.pending[..pad].fill(0.0);
            } else {
                let offset = if self.first {
                    advance - HALF_FFT
                } else {
                    advance
                };
                self.pending.copy_within(offset.., 0);
                self.pending.truncate(needed - offset);
            }
            self.fresh = 0;
            self.first = false;
        }
        Ok(self)
    }

    /// Consume the stream so overlap cannot be flushed twice or reused on restart.
    pub(crate) fn finish<E>(self, emit: impl FnOnce(Window<'_>) -> Result<(), E>) -> Result<(), E> {
        if self.fresh == 0 {
            return Ok(());
        }
        let context = if self.first { 0 } else { HALF_FFT };
        // The overlap and a final fraction of a hop do not make a valid frame.
        let frames = (self.pending.len() - context) / HOP;
        if frames == 0 {
            return Ok(());
        }
        emit(Window {
            pcm: &self.pending,
            first: self.first,
            frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_emit_does_not_leak_audio_to_a_new_stream() {
        let c = Cadence::new(3).unwrap();
        let failed = Framer::new(c).push(&vec![1.0; 2 * c.samples(false)], |_| Err("cancelled"));
        assert!(matches!(failed, Err("cancelled")));
        let fresh = Framer::new(c)
            .push(&[0.5; 161], |_| Err("premature emission"))
            .unwrap();
        fresh
            .finish(|w| {
                assert!(w.first);
                assert_eq!(w.frames, 1);
                assert_eq!(&w.pcm[..161], &[0.5; 161]);
                assert_eq!(w.pcm.len(), 161);
                Ok::<_, ()>(())
            })
            .unwrap();
    }

    #[test]
    fn processor_geometry() {
        for (r, first, nf, regular, nr) in [
            (0, 200, 1, 1680, 8),
            (3, 4040, 25, 5520, 32),
            (6, 7880, 49, 9360, 56),
            (13, 16840, 105, 18320, 112),
        ] {
            let c = Cadence::new(r).unwrap();
            assert_eq!((c.samples(true), c.frames(true)), (first, nf));
            assert_eq!((c.samples(false), c.frames(false)), (regular, nr));
        }
        for r in [1, 2, 4, usize::MAX] {
            assert!(Cadence::new(r).is_none());
        }
    }

    #[test]
    fn windows_match_absolute_offsets_for_arbitrary_packets() {
        for right in [0, 3, 6, 13] {
            let c = Cadence::new(right).unwrap();
            for n in [
                0, 1, 199, 200, 201, 4039, 4040, 4041, 4159, 4160, 9264, 9265, 9279, 9280, 50321,
            ] {
                let pcm: Vec<_> = (1..=n).map(|i| i as f32).collect();
                for packet in [1, 321, 1024, 65536] {
                    let mut framer = Framer::new(c);
                    let mut pos = 0isize;
                    let mut steps = 0;
                    let mut accept = |w: Window<'_>| {
                        assert_eq!(w.first, steps == 0);
                        assert!(w.frames > 0 && w.frames <= c.frames(w.first));
                        let start = if w.first { 0 } else { pos - HALF_FFT as isize };
                        for (i, s) in w.pcm.iter().enumerate() {
                            let k = start + i as isize;
                            assert_eq!(*s, pcm.get(k as usize).copied().unwrap_or(0.0));
                        }
                        pos += (w.frames * HOP) as isize;
                        steps += 1;
                        Ok::<_, ()>(())
                    };
                    for p in pcm.chunks(packet) {
                        framer = framer.push(p, &mut accept).unwrap();
                        assert!(framer.pending.len() < c.samples(false));
                    }
                    framer.finish(accept).unwrap();
                    let frames = n / HOP;
                    assert_eq!(pos as usize, frames * HOP);
                    let expected = usize::from(frames > 0)
                        + frames
                            .saturating_sub(c.frames(true))
                            .div_ceil(c.frames(false));
                    assert_eq!(steps, expected);
                }
            }
        }
    }
}
