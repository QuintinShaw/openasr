//! Recording-local arrival-order speaker cache. Only committed embeddings
//! advance the cache. Lookahead never enters the FIFO.
use std::f32::consts::LN_2;

pub(super) const CHUNK: usize = 340;
pub(super) const RIGHT: usize = 40;
pub(super) const CACHE: usize = 264;
pub(super) const FIFO: usize = 40;
const WIDTH: usize = 512;
type Scores = [f32; 8];

#[derive(Default)]
pub(super) struct History {
    pub embeddings: Vec<f32>,
    stored: Vec<Scores>,
}

impl History {
    pub fn advance(&mut self, fresh: &[f32], probabilities: &[f32], silence: &[f32]) {
        self.commit::<CACHE, FIFO>(fresh, probabilities, silence, CHUNK);
    }

    pub(super) fn commit<const SLOTS: usize, const RECENT: usize>(
        &mut self,
        fresh: &[f32],
        probabilities: &[f32],
        silence: &[f32],
        frames: usize,
    ) {
        // Short streaming windows retain arrival order until the first
        // compression. All of those frames are rescored, like the FIFO.
        const { assert!(SLOTS >= 8 && SLOTS + RECENT <= CACHE + FIFO) };
        let total = self.embeddings.len() / WIDTH + frames;
        if total <= SLOTS + RECENT {
            self.embeddings.extend_from_slice(&fresh[..frames * WIDTH]);
            return;
        }
        // Scores of compressed frames stay fixed. Re-score FIFO frames
        // together with the new chunk, pooling eight 10 ms predictions.
        let previous = self.stored.len();
        let count = total - RECENT;
        let mut pooled = std::mem::take(&mut self.stored);
        for frames in probabilities[previous * 64..count * 64].chunks_exact(64) {
            let mut row = [0.; 8];
            for frame in frames.chunks_exact(8) {
                for (score, p) in row.iter_mut().zip(frame) {
                    *score += p * 0.125;
                }
            }
            pooled.push(row);
        }
        let mut source = std::mem::take(&mut self.embeddings);
        source.extend_from_slice(&fresh[..frames * WIDTH]);
        let mut next = Vec::with_capacity((SLOTS + RECENT) * WIDTH);
        self.stored.reserve(SLOTS);
        for frame in select::<SLOTS>(&pooled) {
            if frame < count {
                next.extend_from_slice(&source[frame * WIDTH..(frame + 1) * WIDTH]);
                self.stored.push(pooled[frame]);
            } else {
                next.extend_from_slice(silence);
                self.stored.push([0.; 8]);
            }
        }
        next.extend_from_slice(&source[count * WIDTH..]);
        self.embeddings = next;
    }
}

// Rank speaker-specific evidence independently before selecting globally.
// A forced separator follows each channel. Fill unused slots with silence.
fn select<const SLOTS: usize>(rows: &[Scores]) -> Vec<usize> {
    let end = rows.len();
    let mut channels: [Vec<(f32, usize)>; 8] = std::array::from_fn(|_| Vec::new());
    for (i, row) in rows.iter().enumerate() {
        let complement = row.map(|p| (1. - p).max(0.25).ln());
        let sum = complement.iter().sum::<f32>();
        for (s, &p) in row.iter().enumerate() {
            if p > 0.5 {
                channels[s].push((p.ln() - complement[s] + sum + LN_2, i));
            }
        }
    }
    // Scale the two per-speaker tiers with the evidence budget. Offline
    // keeps the original 24 and 48 ranks at 264 slots.
    let tier = 24 * SLOTS / CACHE;
    let mut ranked = Vec::new();
    for (s, mut scores) in channels.into_iter().enumerate() {
        if scores.iter().filter(|(score, _)| *score > 0.).count() >= 16 {
            scores.retain(|(score, _)| *score > 0.);
        }
        for (score, i) in &mut scores {
            if *i >= SLOTS {
                *score += 0.05;
            }
        }
        scores.sort_by(|a, b| b.0.total_cmp(&a.0));
        ranked.push((f32::INFINITY, s, end));
        for (rank, (score, i)) in scores.into_iter().enumerate() {
            let boost = if rank < tier {
                3. * LN_2
            } else if rank < 2 * tier {
                LN_2
            } else {
                0.
            };
            ranked.push((score + boost, s, i));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    ranked.truncate(SLOTS);
    ranked.sort_unstable_by_key(|&(_, s, i)| (s, i));
    let mut indices: Vec<_> = ranked.into_iter().map(|(_, _, i)| i).collect();
    indices.resize(SLOTS, end);
    indices
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history_excludes_lookahead_and_keeps_fifo_order() {
        let mut h = History::default();
        for offset in [0, CHUNK, 2 * CHUNK] {
            let fresh: Vec<_> = (offset..offset + CHUNK + RIGHT)
                .flat_map(|i| std::iter::repeat_n(i as f32, WIDTH))
                .collect();
            let probs = vec![0.; (h.embeddings.len() / WIDTH + CHUNK + RIGHT) * 64];
            h.advance(&fresh, &probs, &[-1.; WIDTH]);
            assert_eq!(h.embeddings.len(), (CACHE + FIFO) * WIDTH);
            assert!(h.embeddings[..CACHE * WIDTH].iter().all(|&x| x == -1.));
            assert_eq!(
                &h.embeddings[CACHE * WIDTH..],
                &fresh[(CHUNK - FIFO) * WIDTH..CHUNK * WIDTH]
            );
        }
    }
    #[test]
    fn evidence_grouped_by_channel_with_silence() {
        let mut rows = [[0.; 8]; 300];
        rows[27][0] = 0.9;
        rows[2][1] = 0.8;
        rows[1][1] = 0.5;
        assert_eq!(&select::<CACHE>(&rows)[..4], &[27, 300, 2, 300]);
    }
}
