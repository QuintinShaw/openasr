//! Frame-major Sortformer log mel. Only materialize the requested block and
//! enough waveform context to make its boundary frames independent of chunking.
use crate::models::audio_frontend::{PadMode, StftFramer, center_embed_window};

const FFT: usize = 512;
const BINS: usize = FFT / 2 + 1;
const WINDOW: usize = 400;
const HOP: usize = 160;
const MELS: usize = 128;
const LOG_GUARD: f32 = 1.0 / 16_777_216.0;

pub(super) struct Features {
    stft: StftFramer,
    // The bundled Slaney bank has only 504 nonzero coefficients.
    filters: Vec<Vec<(usize, f32)>>,
}

impl Features {
    pub(super) fn new(fb: &[f32]) -> Result<Self, String> {
        if fb.len() != BINS * MELS || fb.iter().any(|&x| !x.is_finite() || x < 0.0) {
            return Err("invalid Nemotron mel filter bank".into());
        }
        let filters: Vec<Vec<_>> = fb
            .chunks_exact(BINS)
            .map(|row| {
                row.iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, x)| x > 0.0)
                    .collect()
            })
            .collect();
        if filters.iter().any(Vec::is_empty) {
            return Err("empty Nemotron mel filter".into());
        }
        // torch.hann_window(periodic=False) uses WINDOW - 1 as denominator.
        let scale = std::f32::consts::TAU / (WINDOW - 1) as f32;
        let window: Vec<_> = (0..WINDOW)
            .map(|i| 0.5 - 0.5 * (scale * i as f32).cos())
            .collect();
        let stft = StftFramer::new(
            FFT,
            WINDOW,
            HOP,
            PadMode::ZeroCenter,
            center_embed_window(&window, FFT),
        );
        Ok(Self { stft, filters })
    }

    pub(super) fn block(&mut self, pcm: &[f32], start: usize, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0; frames * MELS];
        // HF masks the final centered STFT frame even at an exact hop boundary.
        let valid = (pcm.len() / HOP).saturating_sub(start).min(frames);
        if valid == 0 {
            return out;
        }
        let first = start.saturating_sub((WINDOW / 2).div_ceil(HOP));
        let begin = first * HOP;
        let end = pcm.len().min((start + valid - 1) * HOP + WINDOW / 2);
        // Pre-emphasize the unpadded samples, including the global predecessor
        // at chunk boundaries. Padding first would create a false final edge.
        let mut previous = if begin == 0 { 0.0 } else { pcm[begin - 1] };
        let emphasized: Vec<_> = pcm[begin..end]
            .iter()
            .map(|&sample| {
                let value = sample - 0.97 * previous;
                previous = sample;
                value
            })
            .collect();
        let power = self
            .stft
            .power_spectrogram(&emphasized)
            .expect("fixed Nemotron STFT geometry with nonempty input");
        let rows = power
            .data
            .chunks_exact(BINS)
            .skip(start - first)
            .take(valid);
        for (row, mel) in rows.zip(out.chunks_exact_mut(MELS)) {
            for (dst, filter) in mel.iter_mut().zip(&self.filters) {
                let energy: f32 = filter.iter().map(|&(i, coeff)| row[i] * coeff).sum();
                *dst = (energy + LOG_GUARD).ln();
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_bank() -> Vec<f32> {
        let mut bank = vec![0.0; MELS * BINS];
        for i in 0..MELS {
            bank[i * BINS + i] = 1.0;
        }
        bank
    }

    #[test]
    fn rejects_invalid_filter_banks() {
        assert!(Features::new(&[]).is_err());
        for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let mut bank = unit_bank();
            bank[0] = invalid;
            assert!(Features::new(&bank).is_err());
        }
    }

    #[test]
    fn distinguishes_silence_from_masked_frames() {
        let mut features = Features::new(&unit_bank()).unwrap();
        let out = features.block(&[0.0; 2 * HOP - 1], 0, 3);
        assert_eq!(&out[..MELS], &[LOG_GUARD.ln(); MELS]);
        assert_eq!(&out[MELS..], &[0.0; 2 * MELS]);
        assert_eq!(features.block(&[], usize::MAX, 1), [0.0; MELS]);
    }

    #[test]
    fn preserves_waveform_context_across_block_edges() {
        let pcm: Vec<_> = (0..HOP * 13 + 29)
            .map(|i| (i as f32 * 0.19).sin())
            .collect();
        let mut features = Features::new(&unit_bank()).unwrap();
        let all = features.block(&pcm, 0, 16);
        for start in 0..16 {
            assert_eq!(
                features.block(&pcm, start, 1),
                all[start * MELS..(start + 1) * MELS]
            );
        }
    }

    #[test]
    #[ignore = "requires OPENASR_NEMOTRON_FEATURES with raw f32 PCM, filter banks and HF mel"]
    fn matches_transformers_mel() {
        let dir = std::path::PathBuf::from(std::env::var_os("OPENASR_NEMOTRON_FEATURES").unwrap());
        let load = |name: &str| {
            let bytes = std::fs::read(dir.join(name)).unwrap();
            assert_eq!(bytes.len() % 4, 0);
            bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let pcm = load("zh.f32");
        let expected = load("mel.f32");
        for (bank, max_limit, mean_limit) in
            [("hf.fb", 0.001, 0.00001), ("q8.gguf.fb", 0.0045, 0.001)]
        {
            let mut features = Features::new(&load(bank)).unwrap();
            let actual = features.block(&pcm, 0, pcm.len() / HOP + 1);
            assert_eq!(actual.len(), expected.len());
            let mut max = 0.0_f32;
            let mut sum = 0.0_f64;
            for (a, b) in actual.iter().zip(&expected) {
                let error = (a - b).abs();
                max = max.max(error);
                sum += f64::from(error);
            }
            let mean = sum / actual.len() as f64;
            eprintln!("{bank}: max={max}, mean={mean}");
            assert!(max < max_limit && mean < mean_limit);
        }
    }
}
