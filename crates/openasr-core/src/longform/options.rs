use std::num::NonZeroU32;

use thiserror::Error;

use super::duration::executor_window_limit_samples;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LongFormMode {
    Off,
    Auto,
    Fixed,
    Energy,
    Vad,
}

/// Long-form (Stream-VAD) hysteresis parameters. Tuned for the "clean
/// segmentation" long-form use case (favor fewer, well-bounded slices over
/// low latency, since there is no live listener) rather than realtime
/// endpointing -- see `crate::diarize::vad`'s `DEFAULT_NEURAL_VAD_THRESHOLD` /
/// `DEFAULT_NEURAL_SPEECH_START_MS` / `SHORT_NEURAL_SPEECH_STOP_MS` for the
/// separately-tuned realtime defaults.
///
/// Values validated by a grid sweep (threshold in `0.2..=0.7`,
/// `min_silence_duration_ms` in `150..=1000`, `min_speech_duration_ms` in
/// `80..=250`) over Stream-VAD's per-frame probabilities on a real 5-minute
/// narration recording (`black_cat_poe_ty_5min.wav`): `min_silence_duration_ms`
/// dominates slice granularity (150ms fragments into 100+ sub-sentence spans;
/// 1000ms under-segments into spans up to ~60s that then get re-split by the
/// chunk-length cap anyway), while `threshold` and `min_speech_duration_ms`
/// have only marginal effect in the tested ranges. 450/250/0.5 -- the
/// pre-existing defaults -- sit in the flat, well-behaved part of that
/// surface (64 spans / 242.7s retained speech / 13.6s max span at th=0.5), so
/// they carry over unchanged from the pre-Stream-VAD engine.
#[derive(Debug, Clone, PartialEq)]
pub struct LongFormVadOptions {
    pub threshold: f32,
    pub min_speech_duration_ms: u32,
    pub min_silence_duration_ms: u32,
}

impl Default for LongFormVadOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_speech_duration_ms: 250,
            min_silence_duration_ms: 450,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LongFormOptions {
    pub mode: LongFormMode,
    pub chunk_seconds: f32,
    pub overlap_seconds: f32,
    pub min_chunk_seconds: f32,
    pub max_chunk_seconds: f32,
    pub padding_seconds: f32,
    /// Absolute "definitely not silence" floor, in dBFS.
    ///
    /// This is a **decision** knob and nothing else: it caps the energy VAD's
    /// gate (`vad.rs`) and picks silence-aware cut points
    /// (`slicing::choose_forced_cut`), i.e. it is part of what the pipeline
    /// elides *by*. Code that afterwards checks a plan for lost content must
    /// never measure against it -- doing so is a closed loop that can only
    /// ever agree with the elision it is auditing, which is exactly how a
    /// far-field meeting lost 47% of itself while every guard reported clean.
    /// See `longform::audibility` for the independent reference validation
    /// uses instead, and do not "unify" the two.
    pub energy_silence_threshold_db: f32,
    pub energy_split_search_seconds: f32,
    pub suppress_silent_slices: bool,
    pub carry_prompt_across_slices: bool,
    /// Maximum carried prompt history expressed in model tokens.
    ///
    /// `max_context_chars` remains the product-facing text-tail limit, while
    /// this is the allocation and decoder-context contract. Keeping both is
    /// intentional: character count cannot provide a safe tokenizer-independent
    /// upper bound for KV capacity.
    pub max_context_tokens: usize,
    pub max_context_chars: usize,
    pub fallback_to_energy_when_vad_unavailable: bool,
    pub fallback_to_energy_when_vad_empty: bool,
    pub vad: LongFormVadOptions,
}

impl Default for LongFormOptions {
    fn default() -> Self {
        Self {
            mode: LongFormMode::Auto,
            // The quality default, deliberately not the encoder memory
            // ceiling (`arch::DEFAULT_ENCODER_SAFE_CHUNK_SECONDS`): the two
            // happen to hold the same number today, and unifying them is how
            // the ceiling stopped being able to express a memory fact. See
            // that constant.
            chunk_seconds: crate::arch::DEFAULT_ENCODER_CHUNK_SECONDS,
            overlap_seconds: 0.5,
            min_chunk_seconds: 1.0,
            max_chunk_seconds: crate::arch::DEFAULT_ENCODER_MAX_CHUNK_SECONDS,
            padding_seconds: 0.25,
            energy_silence_threshold_db: -38.0,
            energy_split_search_seconds: 5.0,
            suppress_silent_slices: false,
            carry_prompt_across_slices: true,
            max_context_tokens: 512,
            max_context_chars: 512,
            fallback_to_energy_when_vad_unavailable: true,
            fallback_to_energy_when_vad_empty: true,
            vad: LongFormVadOptions::default(),
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq)]
pub enum LongFormOptionsError {
    #[error("longform chunk_seconds must be finite and > 0, got {value}")]
    InvalidChunkSeconds { value: f32 },
    #[error("longform overlap_seconds must be finite and >= 0, got {value}")]
    InvalidOverlapSeconds { value: f32 },
    #[error("longform overlap_seconds {overlap_seconds} must be < chunk_seconds {chunk_seconds}")]
    OverlapExceedsChunk {
        overlap_seconds: f32,
        chunk_seconds: f32,
    },
    #[error("longform min_chunk_seconds must be finite and > 0, got {value}")]
    InvalidMinChunkSeconds { value: f32 },
    #[error(
        "longform max_chunk_seconds must be finite, >= chunk_seconds and fit in a sample offset, got {value}"
    )]
    InvalidMaxChunkSeconds { value: f32 },
    #[error(
        "longform min_chunk_seconds {min_chunk_seconds} must be <= chunk_seconds {chunk_seconds}"
    )]
    MinChunkExceedsChunk {
        min_chunk_seconds: f32,
        chunk_seconds: f32,
    },
    #[error(
        "longform padding_seconds must be finite, >= 0 and fit in a sample offset, got {value}"
    )]
    InvalidPaddingSeconds { value: f32 },
    #[error(
        "longform energy_split_search_seconds must be finite, > 0 and fit in a sample offset, got {value}"
    )]
    InvalidEnergySearchSeconds { value: f32 },
    #[error("longform max_context_chars must be > 0")]
    InvalidMaxContextChars,
    #[error("longform max_context_tokens must be > 0")]
    InvalidMaxContextTokens,
    #[error("longform vad.threshold must be finite and between 0 and 1, got {value}")]
    InvalidVadThreshold { value: f32 },
}

impl LongFormOptions {
    /// Reject windows that cannot fit even at 1 Hz. Planning checks the actual rate.
    pub fn validate(&self) -> Result<(), LongFormOptionsError> {
        self.validate_for_rate(NonZeroU32::MIN)
    }

    pub(super) fn validate_for_rate(&self, rate: NonZeroU32) -> Result<(), LongFormOptionsError> {
        if !self.chunk_seconds.is_finite() || self.chunk_seconds <= 0.0 {
            return Err(LongFormOptionsError::InvalidChunkSeconds {
                value: self.chunk_seconds,
            });
        }
        if !self.overlap_seconds.is_finite() || self.overlap_seconds < 0.0 {
            return Err(LongFormOptionsError::InvalidOverlapSeconds {
                value: self.overlap_seconds,
            });
        }
        if self.overlap_seconds >= self.chunk_seconds {
            return Err(LongFormOptionsError::OverlapExceedsChunk {
                overlap_seconds: self.overlap_seconds,
                chunk_seconds: self.chunk_seconds,
            });
        }
        if !self.min_chunk_seconds.is_finite() || self.min_chunk_seconds <= 0.0 {
            return Err(LongFormOptionsError::InvalidMinChunkSeconds {
                value: self.min_chunk_seconds,
            });
        }
        if self.min_chunk_seconds > self.chunk_seconds {
            return Err(LongFormOptionsError::MinChunkExceedsChunk {
                min_chunk_seconds: self.min_chunk_seconds,
                chunk_seconds: self.chunk_seconds,
            });
        }
        // Offsets are added to positions in an audio slice before clipping.
        // A slice spans at most isize::MAX bytes, so reserve that much headroom.
        // The chunk bound also covers min_chunk_seconds and overlap_seconds.
        let fits_offset = |seconds| {
            executor_window_limit_samples(seconds, rate)
                .is_ok_and(|samples| samples <= usize::MAX - isize::MAX as usize)
        };
        if self.max_chunk_seconds < self.chunk_seconds || !fits_offset(self.max_chunk_seconds) {
            return Err(LongFormOptionsError::InvalidMaxChunkSeconds {
                value: self.max_chunk_seconds,
            });
        }
        if self.padding_seconds != 0.0 && !fits_offset(self.padding_seconds) {
            return Err(LongFormOptionsError::InvalidPaddingSeconds {
                value: self.padding_seconds,
            });
        }
        if !fits_offset(self.energy_split_search_seconds) {
            return Err(LongFormOptionsError::InvalidEnergySearchSeconds {
                value: self.energy_split_search_seconds,
            });
        }
        if self.max_context_tokens == 0 {
            return Err(LongFormOptionsError::InvalidMaxContextTokens);
        }
        if self.max_context_chars == 0 {
            return Err(LongFormOptionsError::InvalidMaxContextChars);
        }
        if !self.vad.threshold.is_finite() || self.vad.threshold < 0.0 || self.vad.threshold > 1.0 {
            return Err(LongFormOptionsError::InvalidVadThreshold {
                value: self.vad.threshold,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_validate() {
        let options = LongFormOptions::default();
        options.validate().unwrap();
        assert_eq!(options.chunk_seconds, 30.0);
        assert_eq!(options.max_chunk_seconds, 60.0);
    }

    #[test]
    fn window_limit_rejects_durations_unrepresentable_even_at_one_hz() {
        let options = LongFormOptions {
            max_chunk_seconds: 2_f32.powi(usize::BITS as i32 - 1).next_up(),
            ..LongFormOptions::default()
        };
        assert!(matches!(
            options.validate(),
            Err(LongFormOptionsError::InvalidMaxChunkSeconds { .. })
        ));
    }

    #[test]
    fn reject_unaddressable_offsets_before_planning() {
        let rate = NonZeroU32::new(16_000).unwrap();
        for value in [f32::MAX, 2_f32.powi(usize::BITS as i32 - 12)] {
            let padding = LongFormOptions {
                padding_seconds: value,
                ..Default::default()
            };
            let search = LongFormOptions {
                energy_split_search_seconds: value,
                ..Default::default()
            };
            assert_eq!(
                padding.validate_for_rate(rate),
                Err(LongFormOptionsError::InvalidPaddingSeconds { value })
            );
            assert_eq!(
                search.validate_for_rate(rate),
                Err(LongFormOptionsError::InvalidEnergySearchSeconds { value })
            );
            if value == f32::MAX {
                assert!(padding.validate().is_err());
                assert!(search.validate().is_err());
            } else {
                padding.validate().unwrap();
                search.validate().unwrap();
            }
        }
    }

    #[test]
    fn overlap_must_be_less_than_chunk() {
        let options = LongFormOptions {
            overlap_seconds: 30.0,
            ..LongFormOptions::default()
        };
        let error = options.validate().unwrap_err();
        assert!(matches!(
            error,
            LongFormOptionsError::OverlapExceedsChunk { .. }
        ));
    }

    #[test]
    fn prompt_token_envelope_must_be_positive() {
        let options = LongFormOptions {
            max_context_tokens: 0,
            ..LongFormOptions::default()
        };
        assert_eq!(
            options.validate().unwrap_err(),
            LongFormOptionsError::InvalidMaxContextTokens
        );
    }

    #[test]
    fn validate_rejects_non_finite_durations_and_out_of_range_vad_threshold() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                LongFormOptions {
                    chunk_seconds: bad,
                    ..LongFormOptions::default()
                }
                .validate(),
                Err(LongFormOptionsError::InvalidChunkSeconds { .. })
            ));
            assert!(matches!(
                LongFormOptions {
                    overlap_seconds: bad,
                    ..LongFormOptions::default()
                }
                .validate(),
                Err(LongFormOptionsError::InvalidOverlapSeconds { .. })
            ));
            assert!(matches!(
                LongFormOptions {
                    min_chunk_seconds: bad,
                    ..LongFormOptions::default()
                }
                .validate(),
                Err(LongFormOptionsError::InvalidMinChunkSeconds { .. })
            ));
            assert!(matches!(
                LongFormOptions {
                    max_chunk_seconds: bad,
                    ..LongFormOptions::default()
                }
                .validate(),
                Err(LongFormOptionsError::InvalidMaxChunkSeconds { .. })
            ));
            assert!(matches!(
                LongFormOptions {
                    padding_seconds: bad,
                    ..LongFormOptions::default()
                }
                .validate(),
                Err(LongFormOptionsError::InvalidPaddingSeconds { .. })
            ));
            assert!(matches!(
                LongFormOptions {
                    energy_split_search_seconds: bad,
                    ..LongFormOptions::default()
                }
                .validate(),
                Err(LongFormOptionsError::InvalidEnergySearchSeconds { .. })
            ));
        }

        for valid_threshold in [0.0, 0.5, 1.0] {
            let mut o = LongFormOptions::default();
            o.vad.threshold = valid_threshold;
            assert!(o.validate().is_ok());
        }
        for bad_threshold in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
            let mut o = LongFormOptions::default();
            o.vad.threshold = bad_threshold;
            assert!(matches!(
                o.validate(),
                Err(LongFormOptionsError::InvalidVadThreshold { .. })
            ));
        }
    }
}
