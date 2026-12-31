use super::auto::*;
use super::modes::*;
use super::packed::*;
use super::*;
use crate::longform::vad::EnergyLongFormVadProvider;
use crate::longform::{
    LongFormMode, LongFormOptions, LongFormSlicePlan, executor_window_limit_samples,
};
use std::num::NonZeroU32;

fn options_with_mode(mode: LongFormMode) -> LongFormOptions {
    LongFormOptions {
        mode,
        ..LongFormOptions::default()
    }
}

struct SparseVadProvider;
impl LongFormVadProvider for SparseVadProvider {
    fn compute_speech_slices(
        &self,
        _samples: &[f32],
        _sample_rate_hz: u32,
        _options: &LongFormOptions,
    ) -> Result<Vec<LongFormVadSlice>, String> {
        Ok(vec![
            LongFormVadSlice {
                start_sample: 16_000 * 2,
                end_sample: 16_000 * 3,
            },
            LongFormVadSlice {
                start_sample: 16_000 * 20,
                end_sample: 16_000 * 21,
            },
            LongFormVadSlice {
                start_sample: 16_000 * 35,
                end_sample: 16_000 * 36,
            },
        ])
    }
}

fn five_four_second_islands() -> Vec<f32> {
    let mut samples = Vec::new();
    for _ in 0..5 {
        samples.extend(tone(16_000 * 4));
        samples.extend(vec![0.0; 16_000 * 12]);
    }
    samples
}

/// Reports both real speech regions of `auto_mode_prefers_vad_provider_for_long_audio`'s
/// fixture (a leading and a trailing tone burst around a silent middle).
/// It used to report only the leading burst, silently treating the
/// trailing (equally loud) burst as non-speech -- exactly the kind of
/// audible drop `enforce_coverage_dominance` now disqualifies a
/// candidate for, so a VAD provider that actually covers the audio is
/// needed to keep testing "auto mode prefers a real VAD provider" rather
/// than "auto mode disqualifies a broken one" (that is covered by
/// `auto_mode_keeps_best_energy_plan_when_custom_vad_is_over_fragmented`
/// and `auto_mode_prefers_custom_vad_when_energy_keeps_noisy_bridges`).
struct FixedVadProvider;

impl LongFormVadProvider for FixedVadProvider {
    fn compute_speech_slices(
        &self,
        samples: &[f32],
        _sample_rate_hz: u32,
        _options: &LongFormOptions,
    ) -> Result<Vec<LongFormVadSlice>, String> {
        let leading_end = samples.len().min(16_000);
        let mut spans = vec![LongFormVadSlice {
            start_sample: 0,
            end_sample: leading_end,
        }];
        if samples.len() > 32_000 {
            spans.push(LongFormVadSlice {
                start_sample: samples.len() - 16_000,
                end_sample: samples.len(),
            });
        }
        Ok(spans)
    }
}

/// Test shims for the two penalty estimators: the audibility reference is
/// derived from the same samples and layout the penalty is measured on,
/// exactly as `build_auto_plan_candidate` does it.
fn elision_penalty_of(samples: &[f32], layout: &LongFormPlanningLayout) -> usize {
    estimate_elision_penalty(
        samples,
        layout,
        &layout_audibility_reference(samples, 16_000, layout),
    )
}

fn gap_edge_penalty_of(
    samples: &[f32],
    layout: &LongFormPlanningLayout,
    options: &LongFormOptions,
) -> usize {
    estimate_gap_edge_penalty(
        samples,
        layout,
        16_000,
        options,
        &layout_audibility_reference(samples, 16_000, layout),
    )
}

fn tone(samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(samples);
    for i in 0..samples {
        let t = i as f32 / 16_000.0;
        out.push((t * 2.0 * std::f32::consts::PI * 220.0).sin() * 0.2);
    }
    out
}

fn scaled_tone(samples: usize, scale: f32) -> Vec<f32> {
    tone(samples)
        .into_iter()
        .map(|sample| sample * scale)
        .collect()
}

#[test]
fn fixed_mode_generates_multiple_slices() {
    let mut options = options_with_mode(LongFormMode::Fixed);
    options.chunk_seconds = 2.0;
    options.overlap_seconds = 0.5;
    let plan = plan_longform_slices(&tone(16_000 * 6), 16_000, &options, None).unwrap();
    assert!(plan.slices.len() >= 3);
    assert_eq!(plan.slices[0].content_start_sample, 0);
}

#[test]
fn energy_mode_splits_long_audio() {
    let mut samples = tone(16_000 * 6);
    for sample in samples
        .iter_mut()
        .take(16_000 * 3 + 2000)
        .skip(16_000 * 3 - 2000)
    {
        *sample = 0.0;
    }
    let mut options = options_with_mode(LongFormMode::Energy);
    options.chunk_seconds = 2.0;
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert!(plan.slices.len() >= 2);
}

#[test]
fn packed_energy_candidate_removes_long_silence_gaps() {
    let mut samples = tone(16_000);
    samples.extend(vec![0.0; 16_000 * 12]);
    samples.extend(tone(16_000));
    let options = LongFormOptions::default();
    let layout = plan_packed_energy_layout(&samples, 16_000, &options, &|| false)
        .expect("planning")
        .expect("packed");
    assert_eq!(layout.slices.len(), 1);
    assert!(layout.packed_audio_plan.is_some());
    assert!(
        layout
            .packed_audio_plan
            .as_ref()
            .expect("materialization plan")
            .processed_samples
            < samples.len() / 2
    );
    let timeline = layout.timeline;
    assert!(timeline.map_processed_to_original_seconds(0.0) < 0.5);
    assert!(timeline.map_processed_to_original_seconds(1.5) > 10.0);
}

#[test]
fn energy_mode_keeps_moderate_pauses_inside_one_chunk() {
    let mut samples = tone(16_000 * 10);
    samples.extend(vec![0.0; 16_000 * 3]);
    samples.extend(tone(16_000 * 10));
    let options = LongFormOptions::default();
    assert!(
        plan_packed_energy_layout(&samples, 16_000, &options, &|| false)
            .expect("planning")
            .is_some()
    );
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert_eq!(plan.slices.len(), 1);
    assert!(plan.processed_audio.is_none());
}

#[test]
fn empty_audio_returns_empty_plan() {
    let plan = plan_longform_slices(&[], 16_000, &LongFormOptions::default(), None).unwrap();
    assert!(plan.slices.is_empty());
}

#[test]
fn window_limit_overflow_fails_before_slicing() {
    let mut options = options_with_mode(LongFormMode::Fixed);
    options.max_chunk_seconds = 2_f32.powi(usize::BITS as i32 - 1);
    assert!(plan_longform_slices(&[0.0], 1, &options, None).is_ok());
    for (seconds, hz) in [(options.max_chunk_seconds, 2), (2_f32.powi(121), 16_000)] {
        options.max_chunk_seconds = seconds;
        assert!(matches!(
            plan_longform_slices(&[0.0], hz, &options, None),
            Err(LongFormSliceError::InvalidOptions { .. })
        ));
    }
}

#[test]
fn invalid_sample_rate_fails_closed() {
    let error =
        plan_longform_slices(&tone(1600), 0, &LongFormOptions::default(), None).unwrap_err();
    assert!(matches!(error, LongFormSliceError::InvalidSampleRate));
}

#[test]
fn auto_mode_prefers_vad_provider_for_long_audio() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 1.0;
    let mut samples = tone(16_000);
    samples.extend(vec![0.0; 16_000 * 2]);
    samples.extend(tone(16_000));
    let plan = plan_longform_slices(&samples, 16_000, &options, Some(&FixedVadProvider)).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert!(
        provenance.contains("vad-identity") || provenance.contains("vad-packed"),
        "custom VAD must participate in Auto, got {provenance}"
    );
    assert_eq!(plan.slices.len(), 2, "{provenance}");
    // Both real speech regions must survive -- only the true silence
    // between them may be elided.
    if let Some(processed) = plan.processed_audio.as_ref() {
        assert!(
            processed.len() >= 16_000 * 2,
            "packed plan dropped a speech island: {} samples ({provenance})",
            processed.len()
        );
    } else {
        assert!(
            plan.slices
                .iter()
                .all(|slice| slice.kind == AudioSliceKind::Vad),
            "{provenance}"
        );
        assert_eq!(plan.slices[0].content_start_sample, 0);
        assert_eq!(
            plan.slices.last().unwrap().content_end_sample,
            samples.len()
        );
    }
}

#[test]
fn vad_mode_falls_back_to_energy_when_provider_is_unavailable() {
    let mut options = options_with_mode(LongFormMode::Vad);
    options.chunk_seconds = 2.0;
    options.fallback_to_energy_when_vad_unavailable = true;
    let samples = tone(16_000 * 6);
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert!(!plan.slices.is_empty());
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy);
}

#[test]
fn vad_mode_fails_closed_when_provider_is_unavailable_and_fallback_is_disabled() {
    let mut options = options_with_mode(LongFormMode::Vad);
    options.fallback_to_energy_when_vad_unavailable = false;
    let samples = tone(16_000 * 2);
    let error = plan_longform_slices(&samples, 16_000, &options, None).unwrap_err();
    assert!(matches!(error, LongFormSliceError::VadUnavailable));
}

#[test]
fn mid_provider_cancel_stops_planning_before_materialization() {
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct CancelFromInsideProvider {
        canceled: Arc<AtomicBool>,
        legacy_calls: Arc<AtomicUsize>,
    }

    impl LongFormVadProvider for CancelFromInsideProvider {
        fn compute_speech_slices(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
        ) -> Result<Vec<LongFormVadSlice>, String> {
            self.legacy_calls.fetch_add(1, Ordering::Relaxed);
            Ok(Vec::new())
        }

        fn compute_speech_slices_cancellable(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
            canceled: &dyn Fn() -> bool,
        ) -> Result<Vec<LongFormVadSlice>, LongFormVadProviderError> {
            self.canceled.store(true, Ordering::Release);
            assert!(
                canceled(),
                "provider must observe the request cancel source"
            );
            Err(LongFormVadProviderError::Canceled)
        }
    }

    let canceled = Arc::new(AtomicBool::new(false));
    let legacy_calls = Arc::new(AtomicUsize::new(0));
    let provider = CancelFromInsideProvider {
        canceled: Arc::clone(&canceled),
        legacy_calls: Arc::clone(&legacy_calls),
    };
    let gate_called = Cell::new(false);
    let options = options_with_mode(LongFormMode::Vad);

    let error = plan_longform_slices_with_materialization_gate(
        &tone(16_000 * 2),
        16_000,
        &options,
        Some(&provider),
        &|| canceled.load(Ordering::Acquire),
        |_| {
            gate_called.set(true);
            Ok::<(), ()>(())
        },
    )
    .expect_err("mid-provider cancellation must stop planning");

    assert!(matches!(
        error,
        LongFormSlicePlanningError::Planning(LongFormSliceError::Canceled)
    ));
    assert_eq!(legacy_calls.load(Ordering::Relaxed), 0);
    assert!(!gate_called.get());
}

#[test]
fn vad_mode_coalesces_short_adjacent_speech_chunks() {
    struct FragmentedVadProvider;
    impl LongFormVadProvider for FragmentedVadProvider {
        fn compute_speech_slices(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
        ) -> Result<Vec<LongFormVadSlice>, String> {
            Ok(vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000,
                },
                LongFormVadSlice {
                    start_sample: 16_400,
                    end_sample: 32_000,
                },
                LongFormVadSlice {
                    start_sample: 40_000,
                    end_sample: 56_000,
                },
            ])
        }
    }

    let mut options = options_with_mode(LongFormMode::Vad);
    options.chunk_seconds = 4.0;
    options.min_chunk_seconds = 2.5;
    options.vad.min_silence_duration_ms = 100;
    let samples = tone(16_000 * 6);
    let plan =
        plan_longform_slices(&samples, 16_000, &options, Some(&FragmentedVadProvider)).unwrap();
    assert!(
        plan.slices.len() <= 2,
        "coalesced slices: {}",
        plan.slices.len()
    );
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Vad);
}

#[test]
fn vad_mode_packs_adjacent_speech_regions_across_moderate_pauses() {
    struct PausedVadProvider;
    impl LongFormVadProvider for PausedVadProvider {
        fn compute_speech_slices(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
        ) -> Result<Vec<LongFormVadSlice>, String> {
            Ok(vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 4,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 5,
                    end_sample: 16_000 * 9,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 11,
                    end_sample: 16_000 * 15,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 25,
                    end_sample: 16_000 * 29,
                },
            ])
        }
    }

    let mut options = options_with_mode(LongFormMode::Vad);
    options.chunk_seconds = 30.0;
    options.padding_seconds = 0.25;
    options.overlap_seconds = 0.5;
    options.vad.min_silence_duration_ms = 450;
    let samples = tone(16_000 * 30);
    let plan = plan_longform_slices(&samples, 16_000, &options, Some(&PausedVadProvider)).unwrap();
    assert_eq!(plan.slices.len(), 2);
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Vad);
    assert!(plan.slices[0].content_end_sample >= 16_000 * 15);
    assert!(plan.slices[1].content_start_sample >= 16_000 * 25);
}

#[test]
fn auto_mode_keeps_best_energy_plan_when_custom_vad_is_over_fragmented() {
    // The over-fragmented VAD claims speech is only the nine 1s tone
    // bursts and that the 2s, 0.1-scaled tone between each burst is
    // non-speech. That bridge tone (~-34 dBFS) is well above the
    // absolute silence floor (-38 dBFS default), so it reads as
    // "possibly speech" by the conservative standard
    // `enforce_coverage_dominance` applies: both the packed and identity
    // Vad candidates built from this provider get disqualified outright
    // rather than merely outscored, and a full-coverage plan wins
    // instead (which kind -- Energy or Fixed -- wins between themselves
    // is incidental to what this test checks).
    struct OverFragmentedVadProvider;
    impl LongFormVadProvider for OverFragmentedVadProvider {
        fn compute_speech_slices(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
        ) -> Result<Vec<LongFormVadSlice>, String> {
            let mut slices = Vec::new();
            for index in 0..9 {
                let start = index * 16_000 * 3;
                slices.push(LongFormVadSlice {
                    start_sample: start,
                    end_sample: start + 16_000,
                });
            }
            Ok(slices)
        }
    }

    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 8.0;
    options.min_chunk_seconds = 1.0;
    let mut samples = Vec::new();
    for index in 0..9 {
        samples.extend(tone(16_000));
        if index < 8 {
            samples.extend(scaled_tone(16_000 * 2, 0.1));
        }
    }
    let plan =
        plan_longform_slices(&samples, 16_000, &options, Some(&OverFragmentedVadProvider)).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert!(!plan.slices.is_empty());
    assert!(
        matches!(
            plan.slices[0].kind,
            AudioSliceKind::Energy | AudioSliceKind::Fixed
        ),
        "{provenance}"
    );
    assert!(
        plan.processed_audio.is_none(),
        "the winning plan must keep the full recording, not a packed/elided one: {provenance}"
    );
    assert!(
        provenance.contains("core.longform.auto.disqualified:vad-packed:coverage_dominance"),
        "{provenance}"
    );
    assert!(
        provenance.contains("core.longform.auto.disqualified:vad-identity:coverage_dominance"),
        "{provenance}"
    );
}

#[test]
fn auto_mode_can_choose_packed_vad_candidate_for_large_gaps() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let samples = vec![0.0; 16_000 * 40];
    let plan = plan_longform_slices(&samples, 16_000, &options, Some(&SparseVadProvider)).unwrap();
    assert!(plan.processed_audio.is_some());
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Vad);
    assert!(plan.slices.len() <= 2);
    assert!(plan.processed_audio.as_ref().expect("processed").len() < samples.len() / 3);
}

#[test]
fn auto_mode_disqualifies_custom_vad_that_drops_an_audible_bridge() {
    // Previously named `auto_mode_prefers_custom_vad_when_energy_keeps_noisy_bridges`:
    // this provider reports the 10s, 0.4-scaled tone "bridges" between
    // bursts as non-speech, and the old auto-planner preferred it over
    // Energy (which keeps the bridges) purely because it processed fewer
    // samples. That bridge tone is ~-25 dBFS -- clearly audible, well
    // above the -38 dBFS absolute silence floor -- so an external VAD's
    // opinion that it is "non-speech noise" is no longer trusted enough
    // to drop it silently: `enforce_coverage_dominance` disqualifies both
    // Vad candidates outright, and Energy's full-coverage plan (which
    // keeps the bridges) wins instead.
    struct SpeechOnlyVadProvider;
    impl LongFormVadProvider for SpeechOnlyVadProvider {
        fn compute_speech_slices(
            &self,
            _samples: &[f32],
            _sample_rate_hz: u32,
            _options: &LongFormOptions,
        ) -> Result<Vec<LongFormVadSlice>, String> {
            Ok(vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 12,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 22,
                    end_sample: 16_000 * 34,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 44,
                    end_sample: 16_000 * 56,
                },
            ])
        }
    }

    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.min_chunk_seconds = 1.0;
    options.padding_seconds = 0.0;
    options.vad.threshold = 0.1;

    let mut samples = tone(16_000 * 12);
    samples.extend(scaled_tone(16_000 * 10, 0.4));
    samples.extend(tone(16_000 * 12));
    samples.extend(scaled_tone(16_000 * 10, 0.4));
    samples.extend(tone(16_000 * 12));

    let plan =
        plan_longform_slices(&samples, 16_000, &options, Some(&SpeechOnlyVadProvider)).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
    assert!(
        plan.processed_audio.is_none(),
        "the winning plan must keep the audible bridges, not drop them: {provenance}"
    );
    assert!(
        provenance.contains("core.longform.auto.disqualified:vad-packed:coverage_dominance"),
        "{provenance}"
    );
    assert!(
        provenance.contains("core.longform.auto.disqualified:vad-identity:coverage_dominance"),
        "{provenance}"
    );
}

#[test]
fn auto_mode_considers_custom_vad_without_energy_prefilter() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let samples = tone(16_000 * 40);
    let plan = plan_longform_slices(&samples, 16_000, &options, Some(&SparseVadProvider)).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert!(provenance.contains("vad-"), "{provenance}");
}

#[test]
fn auto_mode_prunes_vad_candidate_when_energy_packed_dominates_it() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 8.0;
    options.padding_seconds = 0.0;
    let packed_slices = vec![AudioSlice {
        index: 0,
        kind: AudioSliceKind::Energy,
        start_sample: 0,
        end_sample: 16_000 * 4,
        content_start_sample: 0,
        content_end_sample: 16_000 * 4,
    }];
    let samples = tone(16_000 * 4);
    let energy_candidate = build_auto_plan_candidate(
        AudioSliceKind::Energy,
        LongFormPlanningLayout {
            slices: packed_slices.clone(),
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: Vec::new(),
                seam_samples: 0,
                processed_samples: 16_000 * 4,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &samples,
        16_000 * 20,
        16_000,
        &options,
    );
    let vad_candidate = build_auto_plan_candidate(
        AudioSliceKind::Vad,
        LongFormPlanningLayout {
            slices: packed_slices,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: Vec::new(),
                seam_samples: 0,
                processed_samples: 16_000 * 4,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &samples,
        16_000 * 20,
        16_000,
        &options,
    );
    let mut candidates = vec![vad_candidate, energy_candidate];
    prune_dominated_vad_candidates(&mut candidates);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].kind, AudioSliceKind::Energy);
}

#[test]
fn auto_mode_penalizes_marginal_packed_candidate_when_identity_has_same_chunk_count() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let samples = tone(16_000 * 10);
    let slices = vec![AudioSlice {
        index: 0,
        kind: AudioSliceKind::Energy,
        start_sample: 0,
        end_sample: 16_000 * 10,
        content_start_sample: 0,
        content_end_sample: 16_000 * 10,
    }];
    let identity_candidate = build_auto_plan_candidate(
        AudioSliceKind::Energy,
        LongFormPlanningLayout {
            slices: slices.clone(),
            packed_audio_plan: None,
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &samples,
        16_000 * 120,
        16_000,
        &options,
    );
    let marginal_packed_candidate = build_auto_plan_candidate(
        AudioSliceKind::Energy,
        LongFormPlanningLayout {
            slices,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: Vec::new(),
                seam_samples: 0,
                processed_samples: 16_000 * 10,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &samples,
        16_000 * 120,
        16_000,
        &options,
    );
    let mut candidates = vec![marginal_packed_candidate, identity_candidate];
    let provenance =
        apply_marginal_packed_penalties(&mut candidates, 16_000 * 120, 16_000, &options);
    candidates.sort_by(compare_auto_plan_candidates);
    assert_eq!(candidates.len(), 2);
    assert!(!layout_uses_packed_timeline(&candidates[0].layout));
    assert!(provenance.iter().any(|entry| {
        entry.contains("core.longform.auto.penalized:energy-packed")
            && entry.contains("identity_chunks=1:packed_chunks=1")
    }));
    assert!(candidates[1].contextual_penalty > 0);
}

#[test]
fn auto_mode_penalizes_packed_candidate_when_it_adds_chunks_without_chunk_scale_savings() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;

    let identity_candidate = AutoPlanCandidate {
        kind: AudioSliceKind::Energy,
        score: 1_000,
        processed_samples: 16_000 * 139,
        short_slice_penalty: 0,
        boundary_penalty: 400,
        elision_penalty: 0,
        gap_edge_penalty: 0,
        seam_penalty: 0,
        extra_chunk_penalty: 160_000,
        stability_bias: 0,
        contextual_credit: 0,
        contextual_penalty: 0,
        layout: LongFormPlanningLayout {
            slices: (0..5)
                .map(|index| AudioSlice {
                    index,
                    kind: AudioSliceKind::Energy,
                    start_sample: index * 16_000 * 30,
                    end_sample: (index + 1) * 16_000 * 30,
                    content_start_sample: index * 16_000 * 30,
                    content_end_sample: (index + 1) * 16_000 * 30,
                })
                .collect(),
            packed_audio_plan: None,
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
    };
    let packed_candidate = AutoPlanCandidate {
        kind: AudioSliceKind::Energy,
        score: 900,
        processed_samples: 16_000 * 118,
        short_slice_penalty: 170_000,
        boundary_penalty: 2_200,
        elision_penalty: 52_000,
        gap_edge_penalty: 0,
        seam_penalty: 10_000,
        extra_chunk_penalty: 200_000,
        stability_bias: 0,
        contextual_credit: 0,
        contextual_penalty: 0,
        layout: LongFormPlanningLayout {
            slices: (0..6)
                .map(|index| AudioSlice {
                    index,
                    kind: AudioSliceKind::Energy,
                    start_sample: index * 16_000 * 24,
                    end_sample: (index + 1) * 16_000 * 24,
                    content_start_sample: index * 16_000 * 24,
                    content_end_sample: (index + 1) * 16_000 * 24,
                })
                .collect(),
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 20,
                    };
                    6
                ],
                seam_samples: 16_000 / 10,
                processed_samples: 16_000 * 118,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
    };

    let mut candidates = vec![packed_candidate, identity_candidate];
    let provenance =
        apply_marginal_packed_penalties(&mut candidates, 16_000 * 139, 16_000, &options);
    candidates.sort_by(compare_auto_plan_candidates);

    assert_eq!(candidates[0].kind, AudioSliceKind::Energy);
    assert!(
        !layout_uses_packed_timeline(&candidates[0].layout),
        "{candidates:#?}"
    );
    assert!(
        provenance
            .iter()
            .any(|entry| entry.contains("identity_chunks=5:packed_chunks=6")),
        "{provenance:?}"
    );
}

#[test]
fn auto_mode_penalizes_marginal_vad_candidate_when_energy_shape_matches() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let mut samples = tone(16_000 * 4);
    samples.extend(vec![0.0; 16_000]);
    samples.extend(tone(16_000 * 4));
    let energy_candidate = build_auto_plan_candidate(
        AudioSliceKind::Energy,
        LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Energy,
                    start_sample: 0,
                    end_sample: 16_000 * 3 + 16_000 / 2,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 3 + 16_000 / 2,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Energy,
                    start_sample: 16_000 * 3 + 16_000 / 2,
                    end_sample: 16_000 * 9,
                    content_start_sample: 16_000 * 3 + 16_000 / 2,
                    content_end_sample: 16_000 * 9,
                },
            ],
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: Vec::new(),
                seam_samples: 0,
                processed_samples: 16_000 * 9,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &samples,
        16_000 * 9,
        16_000,
        &options,
    );
    let vad_candidate = build_auto_plan_candidate(
        AudioSliceKind::Vad,
        LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Vad,
                    start_sample: 0,
                    end_sample: 16_000 * 4 + 16_000 / 2,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 4 + 16_000 / 2,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Vad,
                    start_sample: 16_000 * 5,
                    end_sample: 16_000 * 9,
                    content_start_sample: 16_000 * 5,
                    content_end_sample: 16_000 * 9,
                },
            ],
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: Vec::new(),
                seam_samples: 0,
                processed_samples: 16_000 * 8 + 16_000 / 2,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &samples,
        16_000 * 9,
        16_000,
        &options,
    );
    assert!(vad_candidate.boundary_penalty < energy_candidate.boundary_penalty);
    let mut candidates = vec![vad_candidate, energy_candidate];
    let provenance = apply_marginal_vad_penalties(&mut candidates, 16_000 * 9, 16_000, &options);
    candidates.sort_by(compare_auto_plan_candidates);
    assert!(provenance.is_empty());
    assert_eq!(candidates[0].kind, AudioSliceKind::Vad);
    assert_eq!(candidates[0].contextual_penalty, 0);
}

#[test]
fn auto_mode_rewards_material_vad_boundary_gain_for_matching_shape() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;

    let energy_candidate = AutoPlanCandidate {
        kind: AudioSliceKind::Energy,
        score: 1000,
        processed_samples: 16_000 * 30,
        short_slice_penalty: 0,
        boundary_penalty: 700,
        elision_penalty: 0,
        gap_edge_penalty: 0,
        seam_penalty: 0,
        extra_chunk_penalty: 40_000,
        stability_bias: 0,
        contextual_credit: 0,
        contextual_penalty: 0,
        layout: LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Energy,
                    start_sample: 0,
                    end_sample: 16_000 * 15,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 15,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Energy,
                    start_sample: 16_000 * 15,
                    end_sample: 16_000 * 30,
                    content_start_sample: 16_000 * 15,
                    content_end_sample: 16_000 * 30,
                },
            ],
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 15,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 30,
                    },
                ],
                seam_samples: 0,
                processed_samples: 16_000 * 30,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
    };
    let vad_candidate = AutoPlanCandidate {
        kind: AudioSliceKind::Vad,
        score: 1200,
        processed_samples: 16_000 * 30,
        short_slice_penalty: 0,
        boundary_penalty: 100,
        elision_penalty: 0,
        gap_edge_penalty: 0,
        seam_penalty: 0,
        extra_chunk_penalty: 40_000,
        stability_bias: 0,
        contextual_credit: 0,
        contextual_penalty: 0,
        layout: LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Vad,
                    start_sample: 0,
                    end_sample: 16_000 * 15,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 15,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Vad,
                    start_sample: 16_000 * 15,
                    end_sample: 16_000 * 30,
                    content_start_sample: 16_000 * 15,
                    content_end_sample: 16_000 * 30,
                },
            ],
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 15,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 30,
                    },
                ],
                seam_samples: 0,
                processed_samples: 16_000 * 30,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
    };

    assert!(vad_candidate.boundary_penalty < energy_candidate.boundary_penalty);
    assert!(vad_candidate.score > energy_candidate.score);

    let mut candidates = vec![vad_candidate, energy_candidate];
    let provenance = apply_material_vad_boundary_credits(&mut candidates, 16_000, &options);
    candidates.sort_by(compare_auto_plan_candidates);

    assert!(
        provenance
            .iter()
            .any(|entry| entry.contains("auto.rewarded:vad-")),
        "{provenance:?}"
    );
    assert_eq!(candidates[0].kind, AudioSliceKind::Vad, "{candidates:#?}");
    assert!(candidates[0].contextual_credit > 0);
}

#[test]
fn auto_mode_does_not_reward_vad_boundary_gain_when_fragmentation_overhead_cancels_it() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;

    let energy_candidate = AutoPlanCandidate {
        kind: AudioSliceKind::Energy,
        score: 1000,
        processed_samples: 16_000 * 30,
        short_slice_penalty: 0,
        boundary_penalty: 600,
        elision_penalty: 0,
        gap_edge_penalty: 0,
        seam_penalty: 0,
        extra_chunk_penalty: 40_000,
        stability_bias: 0,
        contextual_credit: 0,
        contextual_penalty: 0,
        layout: LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Energy,
                    start_sample: 0,
                    end_sample: 16_000 * 15,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 15,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Energy,
                    start_sample: 16_000 * 15,
                    end_sample: 16_000 * 30,
                    content_start_sample: 16_000 * 15,
                    content_end_sample: 16_000 * 30,
                },
            ],
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 15,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 30,
                    },
                ],
                seam_samples: 0,
                processed_samples: 16_000 * 30,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
    };
    let vad_candidate = AutoPlanCandidate {
        kind: AudioSliceKind::Vad,
        score: 1100,
        processed_samples: 16_000 * 30,
        short_slice_penalty: 350,
        boundary_penalty: 300,
        elision_penalty: 0,
        gap_edge_penalty: 0,
        seam_penalty: 120,
        extra_chunk_penalty: 40_000,
        stability_bias: 0,
        contextual_credit: 0,
        contextual_penalty: 0,
        layout: LongFormPlanningLayout {
            slices: vec![
                AudioSlice {
                    index: 0,
                    kind: AudioSliceKind::Vad,
                    start_sample: 0,
                    end_sample: 16_000 * 15,
                    content_start_sample: 0,
                    content_end_sample: 16_000 * 15,
                },
                AudioSlice {
                    index: 1,
                    kind: AudioSliceKind::Vad,
                    start_sample: 16_000 * 15,
                    end_sample: 16_000 * 30,
                    content_start_sample: 16_000 * 15,
                    content_end_sample: 16_000 * 30,
                },
            ],
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: vec![
                    LongFormVadSlice {
                        start_sample: 0,
                        end_sample: 16_000 * 8,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 8,
                        end_sample: 16_000 * 15,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 15,
                        end_sample: 16_000 * 22,
                    },
                    LongFormVadSlice {
                        start_sample: 16_000 * 22,
                        end_sample: 16_000 * 30,
                    },
                ],
                seam_samples: 16_000 / 10,
                processed_samples: 16_000 * 30,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
    };

    let mut candidates = vec![vad_candidate, energy_candidate];
    let provenance = apply_material_vad_boundary_credits(&mut candidates, 16_000, &options);
    candidates.sort_by(compare_auto_plan_candidates);

    assert!(provenance.is_empty(), "{provenance:?}");
    assert_eq!(
        candidates[0].kind,
        AudioSliceKind::Energy,
        "{candidates:#?}"
    );
    assert_eq!(candidates[1].contextual_credit, 0);
}

#[test]
fn boundary_penalty_prefers_quieter_internal_cuts() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let mut samples = tone(16_000 * 4);
    samples.extend(vec![0.0; 16_000]);
    samples.extend(tone(16_000 * 4));
    let loud_cut = LongFormPlanningLayout {
        slices: vec![
            AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 3 + 16_000 / 2,
                content_start_sample: 0,
                content_end_sample: 16_000 * 3 + 16_000 / 2,
            },
            AudioSlice {
                index: 1,
                kind: AudioSliceKind::Energy,
                start_sample: 16_000 * 3 + 16_000 / 2,
                end_sample: 16_000 * 9,
                content_start_sample: 16_000 * 3 + 16_000 / 2,
                content_end_sample: 16_000 * 9,
            },
        ],
        packed_audio_plan: None,
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };
    let quiet_cut = LongFormPlanningLayout {
        slices: vec![
            AudioSlice {
                index: 0,
                kind: AudioSliceKind::Vad,
                start_sample: 0,
                end_sample: 16_000 * 4 + 16_000 / 2,
                content_start_sample: 0,
                content_end_sample: 16_000 * 4 + 16_000 / 2,
            },
            AudioSlice {
                index: 1,
                kind: AudioSliceKind::Vad,
                start_sample: 16_000 * 5,
                end_sample: 16_000 * 9,
                content_start_sample: 16_000 * 5,
                content_end_sample: 16_000 * 9,
            },
        ],
        packed_audio_plan: None,
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };
    let loud_penalty = estimate_boundary_penalty(&samples, &loud_cut, 16_000, &options);
    let quiet_penalty = estimate_boundary_penalty(&samples, &quiet_cut, 16_000, &options);
    assert!(
        quiet_penalty < loud_penalty,
        "{quiet_penalty} !< {loud_penalty}"
    );
}

#[test]
fn elision_penalty_only_charges_non_silent_removed_gaps() {
    let mut silent_gap_samples = tone(16_000 * 4);
    silent_gap_samples.extend(vec![0.0; 16_000 * 2]);
    silent_gap_samples.extend(tone(16_000 * 4));

    let mut loud_gap_samples = tone(16_000 * 4);
    loud_gap_samples.extend(tone(16_000 * 2));
    loud_gap_samples.extend(tone(16_000 * 4));

    let packed_layout = LongFormPlanningLayout {
        slices: vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 8,
            content_start_sample: 0,
            content_end_sample: 16_000 * 8,
        }],
        packed_audio_plan: Some(PackedAudioMaterializationPlan {
            spans: vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 4,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 6,
                    end_sample: 16_000 * 10,
                },
            ],
            seam_samples: 0,
            processed_samples: 16_000 * 8,
        }),
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };

    let silent_penalty = elision_penalty_of(&silent_gap_samples, &packed_layout);
    let loud_penalty = elision_penalty_of(&loud_gap_samples, &packed_layout);
    assert_eq!(silent_penalty, 0);
    assert!(loud_penalty > 0, "{loud_penalty}");
}

/// Regression test for the long-form code-switch bug: a packed plan whose
/// single kept span truncates the recording (the elided part is *after*
/// the last span, not between two spans) must be penalized just as much
/// as an equivalent interior gap when the truncated part is non-silent.
#[test]
fn elision_penalty_charges_head_and_tail_truncation_like_an_interior_gap() {
    // Kept span covers only the middle third; loud audio is truncated
    // both before the first span and after the last one.
    let mut truncated_both_ends_samples = tone(16_000 * 2);
    truncated_both_ends_samples.extend(tone(16_000 * 4));
    truncated_both_ends_samples.extend(tone(16_000 * 2));
    let truncated_both_ends_layout = LongFormPlanningLayout {
        slices: vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 4,
            content_start_sample: 0,
            content_end_sample: 16_000 * 4,
        }],
        packed_audio_plan: Some(PackedAudioMaterializationPlan {
            spans: vec![LongFormVadSlice {
                start_sample: 16_000 * 2,
                end_sample: 16_000 * 6,
            }],
            seam_samples: 0,
            processed_samples: 16_000 * 4,
        }),
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };

    // Same shape, but the truncated head/tail are true silence -- must
    // stay free, exactly like an interior gap of true silence.
    let mut truncated_silent_ends_samples = vec![0.0_f32; 16_000 * 2];
    truncated_silent_ends_samples.extend(tone(16_000 * 4));
    truncated_silent_ends_samples.extend(vec![0.0_f32; 16_000 * 2]);

    let single_span_penalty =
        elision_penalty_of(&truncated_both_ends_samples, &truncated_both_ends_layout);
    let silent_ends_penalty =
        elision_penalty_of(&truncated_silent_ends_samples, &truncated_both_ends_layout);
    assert!(
        single_span_penalty > 0,
        "loud head/tail truncation must be penalized: {single_span_penalty}"
    );
    assert_eq!(
        silent_ends_penalty, 0,
        "truly silent head/tail truncation must stay free"
    );

    // An equivalent two-span layout that drops the same amount of loud
    // audio, but as one interior gap instead of head+tail, must charge
    // (approximately) the same total penalty -- head/tail truncation is
    // not a discount.
    let interior_gap_layout = LongFormPlanningLayout {
        slices: vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 4,
            content_start_sample: 0,
            content_end_sample: 16_000 * 4,
        }],
        packed_audio_plan: Some(PackedAudioMaterializationPlan {
            spans: vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 2,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 6,
                    end_sample: 16_000 * 8,
                },
            ],
            seam_samples: 0,
            processed_samples: 16_000 * 4,
        }),
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };
    let interior_gap_penalty =
        elision_penalty_of(&truncated_both_ends_samples, &interior_gap_layout);
    assert_eq!(
        single_span_penalty, interior_gap_penalty,
        "head+tail truncation of the same loud audio must cost the same as an interior gap"
    );
}

#[test]
fn gap_edge_penalty_only_charges_non_quiet_gap_edges() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.padding_seconds = 0.0;

    let mut quiet_edge_gap_samples = tone(16_000 * 4);
    quiet_edge_gap_samples.extend(vec![0.0; 16_000 / 2]);
    quiet_edge_gap_samples.extend(scaled_tone(16_000, 0.35));
    quiet_edge_gap_samples.extend(vec![0.0; 16_000 / 2]);
    quiet_edge_gap_samples.extend(tone(16_000 * 4));

    let mut loud_edge_gap_samples = tone(16_000 * 4);
    loud_edge_gap_samples.extend(scaled_tone(16_000 / 2, 0.35));
    loud_edge_gap_samples.extend(vec![0.0; 16_000]);
    loud_edge_gap_samples.extend(scaled_tone(16_000 / 2, 0.35));
    loud_edge_gap_samples.extend(tone(16_000 * 4));

    let packed_layout = LongFormPlanningLayout {
        slices: vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 8,
            content_start_sample: 0,
            content_end_sample: 16_000 * 8,
        }],
        packed_audio_plan: Some(PackedAudioMaterializationPlan {
            spans: vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 4,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 6,
                    end_sample: 16_000 * 10,
                },
            ],
            seam_samples: 0,
            processed_samples: 16_000 * 8,
        }),
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };

    let quiet_penalty = gap_edge_penalty_of(&quiet_edge_gap_samples, &packed_layout, &options);
    let loud_penalty = gap_edge_penalty_of(&loud_edge_gap_samples, &packed_layout, &options);
    assert_eq!(quiet_penalty, 0);
    assert!(loud_penalty > 0, "{loud_penalty}");
}

#[test]
fn seam_penalty_prefers_fewer_splices_for_same_chunk_layout() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.padding_seconds = 0.25;

    let fewer_seams = LongFormPlanningLayout {
        slices: vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 8,
            content_start_sample: 0,
            content_end_sample: 16_000 * 8,
        }],
        packed_audio_plan: Some(PackedAudioMaterializationPlan {
            spans: vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 4,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 6,
                    end_sample: 16_000 * 10,
                },
            ],
            seam_samples: seconds_to_samples(0.10, 16_000),
            processed_samples: 16_000 * 8 + seconds_to_samples(0.10, 16_000),
        }),
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };
    let more_seams = LongFormPlanningLayout {
        slices: vec![AudioSlice {
            index: 0,
            kind: AudioSliceKind::Energy,
            start_sample: 0,
            end_sample: 16_000 * 8,
            content_start_sample: 0,
            content_end_sample: 16_000 * 8,
        }],
        packed_audio_plan: Some(PackedAudioMaterializationPlan {
            spans: vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 2,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 3,
                    end_sample: 16_000 * 5,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 6,
                    end_sample: 16_000 * 8,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 9,
                    end_sample: 16_000 * 11,
                },
            ],
            seam_samples: seconds_to_samples(0.10, 16_000),
            processed_samples: 16_000 * 8 + seconds_to_samples(0.10, 16_000) * 3,
        }),
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };
    let fewer_penalty = estimate_seam_penalty(&fewer_seams, 16_000, &options);
    let more_penalty = estimate_seam_penalty(&more_seams, 16_000, &options);
    assert!(
        more_penalty > fewer_penalty,
        "{more_penalty} !> {fewer_penalty}"
    );
}

#[test]
fn auto_mode_skips_duplicate_energy_like_vad_candidates() {
    let provider = EnergyLongFormVadProvider;
    let mut samples = tone(16_000 * 4);
    samples.extend(vec![0.0; 16_000 * 12]);
    samples.extend(tone(16_000 * 4));
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 8.0;
    let plan = plan_longform_slices(&samples, 16_000, &options, Some(&provider)).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert!(provenance.contains("energy-packed"), "{provenance}");
    assert!(!provenance.contains("vad-"), "{provenance}");
}

#[test]
fn auto_mode_prefers_packed_timeline_for_large_silence_gaps() {
    let samples = five_four_second_islands();
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert!(plan.processed_audio.is_some());
    assert!(plan.slices.len() <= 3);
    assert!(plan.processed_audio.as_ref().expect("processed").len() < samples.len() / 2);
}

#[test]
fn packed_materialization_gate_runs_before_the_pcm_allocation() {
    let samples = five_four_second_islands();
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let mut proposed_samples = None;

    let error = plan_longform_slices_with_materialization_gate(
        &samples,
        16_000,
        &options,
        None,
        &|| false,
        |count| {
            proposed_samples = Some(count);
            Err("memory rejected")
        },
    )
    .expect_err("the gate must stop packed materialization");

    assert!(matches!(
        error,
        LongFormSlicePlanningError::PackedAudioAdmission("memory rejected")
    ));
    let proposed_samples = proposed_samples.expect("packed candidate reached admission");
    assert!(proposed_samples > 0);
    assert!(proposed_samples < samples.len() / 2);
}

#[test]
fn auto_mode_can_elide_cumulative_moderate_gaps() {
    let mut samples = Vec::new();
    for index in 0..4 {
        samples.extend(tone(16_000 * 4));
        if index < 3 {
            samples.extend(vec![0.0; 16_000 * 6]);
        }
    }
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert!(
        plan.processed_audio.is_some(),
        "expected packed timeline candidate"
    );
    assert!(plan.processed_audio.as_ref().expect("processed").len() < samples.len());
    assert!(
        plan.slices.len() <= 2,
        "packed slices: {}",
        plan.slices.len()
    );
}

#[test]
fn auto_mode_prefers_identity_when_same_chunk_packed_savings_are_marginal() {
    let mut samples = Vec::new();
    for index in 0..5 {
        samples.extend(tone(16_000 * 6));
        if index < 4 {
            samples.extend(vec![0.0; 16_000 * 3]);
        }
    }
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert!(plan.processed_audio.is_none(), "{provenance}");
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
    assert!(
        provenance.contains("core.longform.auto.penalized:energy-packed"),
        "{provenance}"
    );
    assert!(
        provenance.contains("core.longform.auto.selected:energy-identity"),
        "{provenance}"
    );
}

#[test]
fn auto_mode_prefers_packed_for_material_quiet_gap_savings() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.padding_seconds = 0.0;

    let mut samples = tone(16_000 * 18);
    samples.extend(vec![0.0; 16_000 * 6]);
    samples.extend(tone(16_000 * 18));

    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert!(plan.processed_audio.is_some(), "{provenance}");
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
    assert!(
        provenance.contains("core.longform.auto.selected:energy-packed"),
        "{provenance}"
    );
    assert!(
        !provenance.contains("core.longform.auto.penalized:energy-packed"),
        "{provenance}"
    );
}

#[test]
fn auto_mode_packs_true_silence_while_keeping_loud_gap_edges() {
    // Previously named `auto_mode_prefers_identity_when_packed_gap_edges_are_loud`:
    // under the pre-fix relative-only gate, the 0.6-scaled tone
    // immediately bordering the true 4s silent middle sat below the
    // gate degenerate-cased to the dominant tone's own level (noise_floor
    // and speech_peak both landed on the majority-amplitude frames in
    // this low-variance clip), so the VAD-detected span boundary landed
    // inside the loud edge tone instead of at the true silence
    // transition. That inflated the elided gap to include real audio,
    // which `estimate_gap_edge_penalty` correctly caught (a nonzero
    // penalty), so identity won. The absolute floor added to `vad.rs`
    // fixes the root cause: the gate can no longer rise above the
    // absolute silence threshold, so detection now finds the boundary
    // exactly at the loud-to-silent transition. The packed plan elides
    // only the true silence, keeps both loud edges, pays zero gap-edge /
    // elision penalty, and wins on its lower processed-sample count --
    // which is now a legitimate win, not a coverage bug.
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.padding_seconds = 0.0;

    let mut samples = tone(16_000 * 18);
    samples.extend(scaled_tone(16_000, 0.6));
    samples.extend(vec![0.0; 16_000 * 4]);
    samples.extend(scaled_tone(16_000, 0.6));
    samples.extend(tone(16_000 * 18));

    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    let provenance = plan.stats.provenance.join("\n");
    assert_eq!(plan.slices[0].kind, AudioSliceKind::Energy, "{provenance}");
    assert!(
        provenance.contains("core.longform.auto.selected:energy-packed"),
        "{provenance}"
    );
    assert!(
        provenance.contains(":gap_edge_penalty=0:") && provenance.contains(":elision_penalty=0:"),
        "the loud edges must not be charged as dropped: {provenance}"
    );
    let processed_len = plan
        .processed_audio
        .as_ref()
        .expect("packed plan elides the true silent middle")
        .len();
    // Only the ~4s true-silence middle may be elided (allow generous
    // slack for forced-cut/search-window boundary snapping); the two
    // loud 1s edge tones must survive.
    assert!(
        processed_len > samples.len() - 16_000 * 5,
        "processed_len={processed_len} dropped more than the true silent middle: {provenance}"
    );
}

#[test]
fn packed_windows_apply_configured_overlap_between_chunks() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.min_chunk_seconds = 15.0;
    options.overlap_seconds = 0.5;

    let spans = vec![
        LongFormVadSlice {
            start_sample: 0,
            end_sample: 16_000 * 18,
        },
        LongFormVadSlice {
            start_sample: 16_000 * 18,
            end_sample: 16_000 * 36,
        },
        LongFormVadSlice {
            start_sample: 16_000 * 36,
            end_sample: 16_000 * 54,
        },
    ];
    let windows =
        pack_processed_spans_into_windows(&spans, 16_000, &options, &[], &TimelineMap::identity());
    assert_eq!(windows.len(), 3, "{windows:#?}");
    assert!(
        windows[1].start_sample < windows[0].end_sample,
        "{windows:#?}"
    );
    assert!(
        windows[2].start_sample < windows[1].end_sample,
        "{windows:#?}"
    );
    assert_eq!(
        windows[1].start_sample,
        windows[0].end_sample.saturating_sub(16_000 / 2),
        "{windows:#?}"
    );
}

fn assert_plan_respects_executor_ceiling(plan: &LongFormSlicePlan, options: &LongFormOptions) {
    let limit = executor_window_limit_samples(
        options.max_chunk_seconds,
        NonZeroU32::new(plan.sample_rate_hz).expect("plan sample rate"),
    )
    .unwrap_or_else(|error| panic!("executor ceiling: {error}"));
    for slice in &plan.slices {
        assert!(
            slice.duration_samples() <= limit,
            "slice {slice:?} duration {} exceeds executor ceiling {limit}",
            slice.duration_samples()
        );
    }
}

fn assert_packed_windows_cover_spans(
    windows: &[LongFormVadSlice],
    spans: &[LongFormVadSlice],
    max_samples: usize,
) {
    assert!(!windows.is_empty(), "expected packed windows");
    let origin = spans[0].start_sample;
    let limit = spans.last().expect("spans").end_sample;
    let mut covered_to = origin;
    for window in windows {
        let duration = window.end_sample.saturating_sub(window.start_sample);
        assert!(
            duration <= max_samples,
            "window {window:?} duration {duration} exceeds {max_samples}"
        );
        assert!(
            window.start_sample <= covered_to,
            "packed coverage gap before {window:?} (covered_to={covered_to})"
        );
        covered_to = covered_to.max(window.end_sample);
    }
    assert_eq!(
        covered_to, limit,
        "packed windows dropped samples before processed end {limit}"
    );
}

#[test]
fn packed_windows_never_exceed_zero_margin_ceiling_with_overlap() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 30.0;
    options.overlap_seconds = 0.5;
    options.min_chunk_seconds = 1.0;
    options.padding_seconds = 0.0;
    let rate = 16_000u32;
    let cap = 30 * rate as usize;
    let spans = vec![
        LongFormVadSlice {
            start_sample: 0,
            end_sample: cap,
        },
        LongFormVadSlice {
            start_sample: cap,
            end_sample: cap * 2,
        },
        LongFormVadSlice {
            start_sample: cap * 2,
            end_sample: cap * 3,
        },
    ];
    let windows =
        pack_processed_spans_into_windows(&spans, rate, &options, &[], &TimelineMap::identity());
    let max_samples =
        executor_window_limit_samples(options.max_chunk_seconds, NonZeroU32::new(rate).unwrap())
            .unwrap();
    assert_eq!(max_samples, 480_000);
    assert_packed_windows_cover_spans(&windows, &spans, max_samples);
    for pair in windows.windows(2) {
        assert!(
            pair[1].start_sample < pair[0].end_sample,
            "configured overlap must still rewind the next window: {windows:#?}"
        );
    }
}

#[test]
fn packed_windows_apply_configured_overlap_not_forced_cut_widening() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 30.0;
    options.overlap_seconds = 0.5;
    options.min_chunk_seconds = 1.0;
    let rate = 16_000u32;
    let cap = 30 * rate as usize;
    let spans = vec![
        LongFormVadSlice {
            start_sample: 0,
            end_sample: cap,
        },
        LongFormVadSlice {
            start_sample: cap,
            end_sample: cap * 2,
        },
    ];
    let windows =
        pack_processed_spans_into_windows(&spans, rate, &options, &[], &TimelineMap::identity());
    assert!(windows.len() >= 2, "{windows:#?}");
    let overlap = windows[0]
        .end_sample
        .saturating_sub(windows[1].start_sample);
    assert_eq!(
        overlap,
        rate as usize / 2,
        "packed overlap must stay at the configured 0.5s, got {overlap} ({windows:#?})"
    );
}

struct CeilingFilledVad {
    total_samples: usize,
    rate: u32,
}

impl LongFormVadProvider for CeilingFilledVad {
    fn compute_speech_slices(
        &self,
        _samples: &[f32],
        _sample_rate_hz: u32,
        _options: &LongFormOptions,
    ) -> Result<Vec<LongFormVadSlice>, String> {
        let dropped = ((2.91 * self.rate as f32).round() as usize).min(self.total_samples);
        let gap = dropped / 10;
        let remainder_gap = dropped - gap * 10;
        let kept = self.total_samples.saturating_sub(dropped);
        let full = self.rate as usize * 30;
        let mut spans = Vec::new();
        let mut cursor = 0usize;
        let mut remaining = kept;
        let mut gaps_left = 10usize;
        while remaining > 0 {
            let take = remaining.min(full);
            spans.push(LongFormVadSlice {
                start_sample: cursor,
                end_sample: cursor + take,
            });
            cursor += take;
            remaining -= take;
            if remaining > 0 && gaps_left > 0 {
                let this_gap = gap + if gaps_left == 1 { remainder_gap } else { 0 };
                cursor += this_gap;
                gaps_left -= 1;
            }
        }
        Ok(spans)
    }
}

#[test]
fn auto_packed_plan_stays_inside_executor_ceiling_on_holey_speech() {
    let sample_rate_hz = 16_000u32;
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 30.0;
    options.overlap_seconds = 0.5;
    options.padding_seconds = 0.0;
    let total_samples = (265.45 * sample_rate_hz as f32).round() as usize;
    let vad = CeilingFilledVad {
        total_samples,
        rate: sample_rate_hz,
    };
    let spans = vad
        .compute_speech_slices(&[], sample_rate_hz, &options)
        .expect("ceiling-filled spans");
    let mut samples = vec![0.0_f32; total_samples];
    let voiced = tone(total_samples);
    for span in &spans {
        samples[span.start_sample..span.end_sample]
            .copy_from_slice(&voiced[span.start_sample..span.end_sample]);
    }
    let mut processed_spans = Vec::new();
    let mut cursor = 0usize;
    for span in &spans {
        let len = span.end_sample.saturating_sub(span.start_sample);
        processed_spans.push(LongFormVadSlice {
            start_sample: cursor,
            end_sample: cursor + len,
        });
        cursor += len;
    }
    let packed_windows = pack_processed_spans_into_windows(
        &processed_spans,
        sample_rate_hz,
        &options,
        &samples,
        &TimelineMap::identity(),
    );
    let max_samples = executor_window_limit_samples(
        options.max_chunk_seconds,
        NonZeroU32::new(sample_rate_hz).unwrap(),
    )
    .unwrap();
    assert_packed_windows_cover_spans(&packed_windows, &processed_spans, max_samples);

    let plan = plan_longform_slices(&samples, sample_rate_hz, &options, Some(&vad)).unwrap();
    assert!(
        plan.stats
            .provenance
            .iter()
            .any(|entry| entry.contains("core.longform.auto.selected:vad-")),
        "non-EnergyLike VAD must win Auto, got {:?}",
        plan.stats.provenance
    );
    assert_plan_respects_executor_ceiling(&plan, &options);
}

#[test]
fn plan_longform_slices_tenth_second_ceiling_matches_envelope_for_fixed_and_packed() {
    let sample_rate_hz = 16_000u32;
    let limit =
        executor_window_limit_samples(0.1, NonZeroU32::new(sample_rate_hz).unwrap()).unwrap();
    assert_eq!(limit, 1_601);
    assert_eq!(seconds_to_samples(0.1, sample_rate_hz), 1_600);

    let mut fixed = options_with_mode(LongFormMode::Fixed);
    fixed.chunk_seconds = 0.1;
    fixed.max_chunk_seconds = 0.1;
    fixed.min_chunk_seconds = 0.05;
    fixed.overlap_seconds = 0.0;
    fixed.padding_seconds = 0.0;
    let samples = tone(sample_rate_hz as usize);
    let fixed_plan = plan_longform_slices(&samples, sample_rate_hz, &fixed, None).unwrap();
    assert_plan_respects_executor_ceiling(&fixed_plan, &fixed);

    let mut packed = options_with_mode(LongFormMode::Auto);
    packed.chunk_seconds = 0.1;
    packed.max_chunk_seconds = 0.1;
    packed.min_chunk_seconds = 0.05;
    packed.overlap_seconds = 0.0;
    packed.padding_seconds = 0.0;
    let island = sample_rate_hz as usize;
    let mut packed_samples = tone(island);
    packed_samples.extend(vec![0.0; island]);
    packed_samples.extend(tone(island));
    let vad = FixedVadProvider;
    let packed_plan =
        plan_longform_slices(&packed_samples, sample_rate_hz, &packed, Some(&vad)).unwrap();
    assert!(
        packed_plan.processed_audio.is_some(),
        "0.1s Auto+VAD with a silent hole must select a packed plan, got {:?}",
        packed_plan.stats.provenance
    );
    assert_plan_respects_executor_ceiling(&packed_plan, &packed);

    let mut processed = tone(island);
    processed.extend(tone(island));
    let processed_spans = vec![
        LongFormVadSlice {
            start_sample: 0,
            end_sample: island,
        },
        LongFormVadSlice {
            start_sample: island,
            end_sample: island * 2,
        },
    ];
    let packed_windows = pack_processed_spans_into_windows(
        &processed_spans,
        sample_rate_hz,
        &packed,
        &processed,
        &TimelineMap::identity(),
    );
    assert_packed_windows_cover_spans(&packed_windows, &processed_spans, limit);
}

#[test]
fn packed_layout_processed_samples_include_window_overlap_cost() {
    let layout = LongFormPlanningLayout {
        slices: vec![
            AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 16_000 * 30,
                content_start_sample: 0,
                content_end_sample: 16_000 * 30,
            },
            AudioSlice {
                index: 1,
                kind: AudioSliceKind::Energy,
                start_sample: 16_000 * 30 - 16_000 / 2,
                end_sample: 16_000 * 40,
                content_start_sample: 16_000 * 30 - 16_000 / 2,
                content_end_sample: 16_000 * 40,
            },
        ],
        packed_audio_plan: Some(PackedAudioMaterializationPlan {
            spans: vec![
                LongFormVadSlice {
                    start_sample: 0,
                    end_sample: 16_000 * 20,
                },
                LongFormVadSlice {
                    start_sample: 16_000 * 20,
                    end_sample: 16_000 * 40,
                },
            ],
            seam_samples: 0,
            processed_samples: 16_000 * 40,
        }),
        timeline: TimelineMap::identity(),
        selection_provenance: Vec::new(),
    };

    let estimated = estimate_layout_processed_samples(&layout, 16_000 * 40, 16_000, 0.0, 120.0);
    assert_eq!(estimated, 16_000 * 40 + 16_000 / 2);
}

#[test]
fn packed_candidates_do_not_get_implicit_score_bonus() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 1.0;
    options.min_chunk_seconds = 0.5;
    options.padding_seconds = 0.0;
    let slices = vec![AudioSlice {
        index: 0,
        kind: AudioSliceKind::Energy,
        start_sample: 0,
        end_sample: 16_000,
        content_start_sample: 0,
        content_end_sample: 16_000,
    }];
    let identity_candidate = build_auto_plan_candidate(
        AudioSliceKind::Energy,
        LongFormPlanningLayout {
            slices: slices.clone(),
            packed_audio_plan: None,
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &tone(16_000),
        16_000,
        16_000,
        &options,
    );
    let packed_candidate = build_auto_plan_candidate(
        AudioSliceKind::Energy,
        LongFormPlanningLayout {
            slices,
            packed_audio_plan: Some(PackedAudioMaterializationPlan {
                spans: Vec::new(),
                seam_samples: 0,
                processed_samples: 16_000,
            }),
            timeline: TimelineMap::identity(),
            selection_provenance: Vec::new(),
        },
        &tone(16_000),
        16_000,
        16_000,
        &options,
    );
    assert_eq!(
        packed_candidate.processed_samples,
        identity_candidate.processed_samples
    );
    assert_eq!(
        packed_candidate.short_slice_penalty,
        identity_candidate.short_slice_penalty
    );
    assert_eq!(packed_candidate.score, identity_candidate.score);
}

fn single_span(samples: &[f32]) -> Vec<LongFormVadSlice> {
    vec![LongFormVadSlice {
        start_sample: 0,
        end_sample: samples.len(),
    }]
}

#[test]
fn vad_force_cut_lands_on_low_energy_dip_not_arithmetic_boundary() {
    let mut options = options_with_mode(LongFormMode::Vad);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 30.0;
    options.overlap_seconds = 0.5;
    options.energy_split_search_seconds = 5.0;
    // 45s of tone with a 1s silent dip at 27s: inside the [25s, 35s] search
    // window but clearly off the 30s arithmetic boundary.
    let mut samples = tone(16_000 * 45);
    for sample in samples.iter_mut().take(16_000 * 28).skip(16_000 * 27) {
        *sample = 0.0;
    }
    let slices =
        plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
    assert!(slices.len() >= 2, "{slices:#?}");
    let cut = slices[0].content_end_sample;
    assert!(
        cut > 16_000 * 27 && cut < 16_000 * 28,
        "cut {cut} did not land on the 27s dip"
    );
    assert!(cut < 16_000 * 29, "cut {cut} landed near the 30s boundary");
    // Genuine pause -> base 0.5s overlap into the next slice.
    assert_eq!(
        slices[1].content_start_sample,
        cut - 16_000 / 2,
        "{slices:#?}"
    );
}

#[test]
fn energy_cut_lands_on_pause_when_chunk_equals_max() {
    let mut options = options_with_mode(LongFormMode::Energy);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 30.0;
    options.overlap_seconds = 0.5;
    options.energy_split_search_seconds = 5.0;
    options.padding_seconds = 0.0;
    let mut samples = tone(16_000 * 45);
    for sample in samples.iter_mut().take(16_000 * 28).skip(16_000 * 27) {
        *sample = 0.0;
    }
    let slices = plan_energy_slices(&samples, 16_000, &options);
    assert!(slices.len() >= 2, "{slices:#?}");
    let cut = slices[0].content_end_sample;
    assert!(
        cut > 16_000 * 27 && cut < 16_000 * 28,
        "cut {cut} did not land on the 27s dip"
    );
}

#[test]
fn energy_short_tail_folds_into_current_window_only_within_ceiling() {
    let mut options = options_with_mode(LongFormMode::Energy);
    options.chunk_seconds = 6.0;
    options.overlap_seconds = 0.25;
    options.min_chunk_seconds = 0.2;
    options.energy_split_search_seconds = 1.0;
    options.padding_seconds = 0.25;
    let mut samples = vec![0.5; 176_160];
    samples[80_000..81_600].fill(0.0);
    // The quiet final frame is still audio. Its midpoint would create a
    // tiny tail even though the overlap makes that window look long enough.
    samples[176_000..].fill(0.1);

    options.max_chunk_seconds = 6.25;
    let merged = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert_plan_respects_executor_ceiling(&merged, &options);
    assert_eq!(merged.slices.len(), 2);
    assert_eq!(merged.slices[0].content_end_sample, 80_800);
    assert_eq!(merged.slices[0].end_sample, 84_800);
    assert_eq!(merged.slices[1].content_start_sample, 76_800);
    assert_eq!(merged.slices[1].start_sample, 76_480);
    assert_eq!(merged.slices[1].end_sample, samples.len());
    assert_eq!(merged.slices[1].content_end_sample, samples.len());

    options.max_chunk_seconds = 6.203125;
    let separate = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert_plan_respects_executor_ceiling(&separate, &options);
    assert_eq!(separate.slices.len(), 3);
    assert_eq!(separate.slices[0], merged.slices[0]);
    assert_eq!(separate.slices[1].content_start_sample, 76_800);
    assert_eq!(separate.slices[1].content_end_sample, 176_025);
    assert_eq!(separate.slices[1].start_sample, 76_788);
    assert_eq!(separate.slices[1].end_sample, 176_037);
    assert_eq!(separate.slices[2].content_start_sample, 172_025);
    assert_eq!(separate.slices[2].start_sample, 168_025);
    assert_eq!(separate.slices[2].end_sample, samples.len());
    assert_eq!(separate.slices[2].content_end_sample, samples.len());
}

#[test]
fn packed_subdivide_lands_on_pause_when_chunk_equals_max() {
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 30.0;
    options.overlap_seconds = 0.5;
    options.energy_split_search_seconds = 5.0;
    options.padding_seconds = 0.0;
    let mut samples = tone(16_000 * 45);
    for sample in samples.iter_mut().take(16_000 * 28).skip(16_000 * 27) {
        *sample = 0.0;
    }
    let spans = single_span(&samples);
    let windows = pack_processed_spans_into_windows(
        &spans,
        16_000,
        &options,
        &samples,
        &TimelineMap::identity(),
    );
    assert!(windows.len() >= 2, "{windows:#?}");
    let cut = windows[0].end_sample;
    assert!(
        cut > 16_000 * 27 && cut < 16_000 * 28,
        "packed subdivide cut {cut} did not land on the 27s dip"
    );
}

#[test]
fn vad_force_cut_grows_past_chunk_toward_pause_within_ceiling() {
    let mut options = options_with_mode(LongFormMode::Vad);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 55.0;
    options.energy_split_search_seconds = 5.0;
    // Pauseless through the 30s target and its window; the first real pause is
    // a 1s dip at 40s, past chunk but under the 55s ceiling.
    let mut samples = tone(16_000 * 60);
    for sample in samples.iter_mut().take(16_000 * 41).skip(16_000 * 40) {
        *sample = 0.0;
    }
    let slices =
        plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
    let cut = slices[0].content_end_sample;
    assert!(
        cut > 16_000 * 40 && cut < 16_000 * 41,
        "expected growth to the 40s pause, got {cut}"
    );
    assert!(
        cut > 16_000 * 30,
        "region should grow past the 30s chunk target"
    );
    assert!(cut < 16_000 * 55, "region must stay under the 55s ceiling");
}

#[test]
fn vad_force_cut_at_ceiling_widens_overlap_when_pauseless() {
    let mut options = options_with_mode(LongFormMode::Vad);
    options.chunk_seconds = 30.0;
    options.max_chunk_seconds = 40.0;
    options.overlap_seconds = 0.5;
    options.energy_split_search_seconds = 5.0;
    // 90s of unbroken tone: no pause anywhere. max_chunk must still bound each
    // slice (proving it is a real ceiling, not the dead parameter it was on
    // this path), and the forced cut widens the overlap.
    let samples = tone(16_000 * 90);
    let slices =
        plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
    assert!(
        slices.len() >= 2,
        "pauseless region must still be split, got {}",
        slices.len()
    );
    let max_chunk_samples = 16_000 * 40;
    for slice in &slices {
        assert!(
            slice.content_duration_samples() <= max_chunk_samples,
            "slice exceeds the ceiling: {slice:?}"
        );
    }
    let overlap = slices[0].content_end_sample - slices[1].content_start_sample;
    assert_eq!(
        overlap, 16_000,
        "forced overlap should widen to 1s, got {overlap}"
    );
    assert!(
        overlap > 16_000 / 2,
        "widened overlap must exceed the 0.5s base"
    );
}

#[test]
fn vad_region_shorter_than_chunk_stays_single_slice() {
    let mut options = options_with_mode(LongFormMode::Vad);
    options.chunk_seconds = 30.0;
    let samples = tone(16_000 * 20);
    let slices =
        plan_vad_slices_from_speech_spans(&samples, 16_000, &options, single_span(&samples));
    assert_eq!(slices.len(), 1);
    assert_eq!(slices[0].content_start_sample, 0);
    assert_eq!(slices[0].content_end_sample, samples.len());
}

/// Regression for the mimo-asr/firered-llm "30.2s per-chunk cap" bug: a
/// `GlobalQuadratic` family whose dedicated executor fails closed at
/// exactly its declared `max_safe_chunk_seconds` (zero extra margin, the
/// `mimo_asr` shape) gets `chunk_seconds == max_chunk_seconds == 30.0`
/// from `apply_encoder_attention_span_longform_safety_policy`. Before the
/// fix, `plan_fixed_slices` merged any tail shorter than
/// `min_chunk_seconds` (default 1.0s) straight into the previous 30.0s
/// chunk with no cap check, so a 30.2s clip (30.0s chunk + a 0.2s tail)
/// produced a single 30.2s slice -- past the 30.0s executor cap with zero
/// tolerance. Matrix covers the exact reported duration (30.2s) plus its
/// neighbors: comfortably under cap (29.9s), exactly at cap (30.0s), and
/// a case requiring a real second chunk regardless (60.0s).
#[test]
fn fixed_mode_never_exceeds_zero_margin_family_chunk_cap() {
    let sample_rate_hz = 16_000u32;
    let max_chunk_seconds = 30.0f32;
    for total_seconds in [29.9f32, 30.0, 30.2, 60.0] {
        let mut options = options_with_mode(LongFormMode::Fixed);
        options.chunk_seconds = max_chunk_seconds;
        options.max_chunk_seconds = max_chunk_seconds;
        let total_samples = (total_seconds * sample_rate_hz as f32).round() as usize;
        let samples = tone(total_samples);
        let plan = plan_longform_slices(&samples, sample_rate_hz, &options, None).unwrap();
        assert_plan_respects_executor_ceiling(&plan, &options);
        // Full coverage must still hold: nothing gets silently dropped by
        // refusing to merge the short tail into the previous chunk.
        assert_eq!(
            plan.slices
                .last()
                .expect("non-empty plan")
                .content_end_sample,
            total_samples,
            "total_seconds={total_seconds}: plan must still cover the full clip"
        );
    }
}

/// Same zero-margin family shape, but through `LongFormMode::Auto`'s
/// multi-candidate selection: a continuous, pause-free 30.2s tone (no
/// clean silence point for the energy/VAD planners to land on) is exactly
/// the shape that let the defective `Fixed` candidate look best (full
/// coverage, single chunk, no wasted overlap) and win selection, handing
/// the mimo-asr executor an over-cap slice.
#[test]
fn auto_mode_never_exceeds_zero_margin_family_chunk_cap_on_pauseless_audio() {
    let sample_rate_hz = 16_000u32;
    let max_chunk_seconds = 30.0f32;
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = max_chunk_seconds;
    options.max_chunk_seconds = max_chunk_seconds;
    let total_samples = (30.2f32 * sample_rate_hz as f32).round() as usize;
    let samples = tone(total_samples);
    let plan = plan_longform_slices(&samples, sample_rate_hz, &options, None).unwrap();
    assert_plan_respects_executor_ceiling(&plan, &options);
    assert_eq!(
        plan.slices
            .last()
            .expect("non-empty plan")
            .content_end_sample,
        total_samples,
        "auto-selected plan must still cover the full clip"
    );
}

/// Deterministic stand-in for a far-field meeting recording: a loud talker
/// near the mic for the first 6s of each minute, a long stretch of quiet
/// talkers around -50 dBFS, then a genuinely silent tail. The quiet
/// talkers sit *below* the pipeline's absolute silence floor
/// (`energy_silence_threshold_db`, -38 dBFS), which is the level profile
/// of the real 360s meeting that lost 47% of itself to a packed plan.
fn far_field_speech_below_the_vad_silence_floor(total_seconds: f32) -> Vec<f32> {
    const SAMPLE_RATE: usize = 16_000;
    const BLOCK_SECONDS: usize = 60;
    const LOUD_SECONDS: usize = 6;
    const QUIET_SECONDS: usize = 49;
    const LOUD_AMPLITUDE: f32 = 0.07;
    const QUIET_AMPLITUDE: f32 = 0.0056;
    const SILENCE_AMPLITUDE: f32 = 0.0001;

    let total_samples = (total_seconds * SAMPLE_RATE as f32) as usize;
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    (0..total_samples)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = (state >> 40) as f32 / 8_388_608.0 - 1.0;
            let offset = (index / SAMPLE_RATE) % BLOCK_SECONDS;
            let amplitude = if offset < LOUD_SECONDS {
                LOUD_AMPLITUDE
            } else if offset < LOUD_SECONDS + QUIET_SECONDS {
                QUIET_AMPLITUDE
            } else {
                SILENCE_AMPLITUDE
            };
            noise * amplitude
        })
        .collect()
}

/// The *old* audible-content test, spelled out here rather than called:
/// scan a dropped range against the VAD's own absolute silence floor.
/// Kept as a local definition on purpose -- it is the criterion the guard
/// must never go back to, so the test owns it and no future "unify the
/// constants" edit can quietly reconnect the production guard to it.
fn drops_anything_above_the_vad_silence_floor(
    samples: &[f32],
    dropped: &[(usize, usize)],
    options: &LongFormOptions,
) -> bool {
    let floor_linear = 10.0_f32.powf(options.energy_silence_threshold_db / 20.0);
    let window_samples = 16_000 / 2;
    dropped.iter().any(|(start, end)| {
        let mut cursor = *start;
        while cursor < *end {
            let window_end = (cursor + window_samples).min(*end);
            if rms(&samples[cursor..window_end]) > floor_linear {
                return true;
            }
            cursor = window_end;
        }
        false
    })
}

/// The invariant the coverage guard exists for, asserted from both sides.
///
/// The energy VAD elides what falls under `energy_silence_threshold_db`,
/// so a guard that measures "audible" against that same floor reads its
/// own input back and can never disagree with it -- a closed loop, not a
/// mis-tuned constant. This test pins both halves: the legacy floor is
/// blind to everything this packed candidate throws away (so if someone
/// re-derives the guard from `energy_silence_threshold_db`, the first
/// assertion's counterfactual stops holding and the third fails), while
/// the plan-independent audibility reference sees it and the planner ends
/// up on a full-coverage layout.
#[test]
fn coverage_guard_is_independent_of_the_vad_silence_floor() {
    let samples = far_field_speech_below_the_vad_silence_floor(360.0);
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;

    let packed_layout = plan_packed_energy_layout(&samples, 16_000, &options, &|| false)
        .expect("planning")
        .expect("energy VAD must produce a packed candidate for this profile");
    let (_, dropped) = candidate_kept_and_dropped_ranges(&packed_layout, samples.len());
    let dropped_seconds: f32 = dropped
        .iter()
        .map(|(start, end)| end.saturating_sub(*start) as f32 / 16_000.0)
        .sum();
    assert!(
        dropped_seconds > 60.0,
        "fixture must exercise a large elision, got {dropped_seconds:.1}s"
    );
    assert!(
        !drops_anything_above_the_vad_silence_floor(&samples, &dropped, &options),
        "the VAD's own floor cannot see the {dropped_seconds:.1}s it elided -- \
             that closed loop is what this guard must not depend on"
    );

    let candidate = build_auto_plan_candidate(
        AudioSliceKind::Energy,
        packed_layout,
        &samples,
        samples.len(),
        16_000,
        &options,
    );
    let drop = candidate_drops_audible_content(&candidate, &samples, 16_000)
        .expect("the audibility reference must see sub-floor speech being dropped");
    assert!(
        drop.peak_dbfs < options.energy_silence_threshold_db,
        "the flagged window ({:.1} dBFS) must be one the VAD floor would have cleared",
        drop.peak_dbfs
    );

    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert!(
        plan.processed_audio.is_none(),
        "auto must fall back to a full-coverage layout: {:?}",
        plan.stats.provenance
    );
    assert!(
        plan.stats.provenance.iter().any(|line| line
            .contains("core.longform.auto.disqualified:energy-packed:coverage_dominance")),
        "the disqualification must be visible in provenance: {:?}",
        plan.stats.provenance
    );
}

/// The other side of the guard: a normally levelled recording whose pauses
/// really are room tone must still get the packed layout. The guard is a
/// content-loss backstop, not a ban on eliding silence -- if this starts
/// failing, the audibility margin has been tightened into a blanket "never
/// pack" and the compute saving is gone.
#[test]
fn packed_layout_survives_when_the_elided_gaps_are_real_room_tone() {
    const SPEECH_SECONDS: usize = 20;
    const GAP_SECONDS: usize = 25;
    let mut samples = Vec::new();
    for block in 0..4 {
        samples.extend(scaled_tone(16_000 * SPEECH_SECONDS, 1.0));
        let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (block as u64);
        samples.extend((0..16_000 * GAP_SECONDS).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // ~-72 dBFS room tone: far under the speech, and far under
            // the audibility reference derived from it.
            ((state >> 40) as f32 / 8_388_608.0 - 1.0) * 0.0004
        }));
    }
    let mut options = options_with_mode(LongFormMode::Auto);
    options.chunk_seconds = 30.0;
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert!(
        plan.processed_audio.is_some(),
        "true room-tone gaps must still be packed out: {:?}",
        plan.stats.provenance
    );
}

#[test]
fn fractional_chunk_rounding_never_exceeds_executor_ceiling_on_energy_vad_and_packed_subdivide() {
    let sample_rate_hz = 16_000u32;
    let chunk_seconds = 1_048.679_7_f32;
    let limit = executor_window_limit_samples(
        chunk_seconds,
        NonZeroU32::new(sample_rate_hz).expect("non-zero rate"),
    )
    .expect("valid ceiling");
    let total_samples = seconds_to_samples(chunk_seconds, sample_rate_hz);
    assert!(
        total_samples > limit,
        "fixture must hit the f32-round vs exact-ceil gap: {total_samples} <= {limit}"
    );
    let samples = vec![0.0_f32; total_samples];
    let spans = vec![LongFormVadSlice {
        start_sample: 0,
        end_sample: total_samples,
    }];
    let assert_covered = |slices: &[AudioSlice], path: &str| {
        assert!(!slices.is_empty(), "{path}: expected slices");
        assert_eq!(slices[0].start_sample, 0, "{path}: start");
        let mut covered = 0usize;
        let mut content_covered = 0usize;
        for slice in slices {
            assert!(
                slice.duration_samples() <= limit,
                "{path}: slice duration {} exceeds ceiling {limit}: {slice:?}",
                slice.duration_samples()
            );
            assert!(
                slice.start_sample <= covered,
                "{path}: window gap before {slice:?} (covered={covered})"
            );
            covered = covered.max(slice.end_sample);
            assert!(
                slice.content_start_sample <= content_covered,
                "{path}: content gap before {slice:?} (covered={content_covered})"
            );
            content_covered = content_covered.max(slice.content_end_sample);
        }
        assert_eq!(covered, total_samples, "{path}: window coverage");
        assert_eq!(content_covered, total_samples, "{path}: content coverage");
    };

    let mut energy_options = options_with_mode(LongFormMode::Energy);
    energy_options.chunk_seconds = chunk_seconds;
    energy_options.max_chunk_seconds = chunk_seconds;
    assert_covered(
        &plan_energy_slices(&samples, sample_rate_hz, &energy_options),
        "energy",
    );

    let mut vad_options = options_with_mode(LongFormMode::Vad);
    vad_options.chunk_seconds = chunk_seconds;
    vad_options.max_chunk_seconds = chunk_seconds;
    assert_covered(
        &plan_vad_slices_from_speech_spans(&samples, sample_rate_hz, &vad_options, spans.clone()),
        "vad",
    );

    let mut packed_options = options_with_mode(LongFormMode::Auto);
    packed_options.chunk_seconds = chunk_seconds;
    packed_options.max_chunk_seconds = chunk_seconds;
    let subdivided = subdivide_processed_spans_silence_aware(
        &spans,
        sample_rate_hz,
        &packed_options,
        &samples,
        &TimelineMap::identity(),
    );
    assert!(!subdivided.is_empty(), "packed: expected subdivided spans");
    assert_eq!(subdivided[0].start_sample, 0, "packed: start");
    let mut covered = 0usize;
    for span in &subdivided {
        let len = span.end_sample.saturating_sub(span.start_sample);
        assert!(
            len <= limit,
            "packed: subdivided span {span:?} duration {len} exceeds ceiling {limit}"
        );
        assert!(
            span.start_sample <= covered,
            "packed: gap before {span:?} (covered={covered})"
        );
        covered = covered.max(span.end_sample);
    }
    assert_eq!(covered, total_samples, "packed: coverage");
}

#[test]
fn longform_en_zh_fixture_energy_slices_overlap_at_seams() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/longform_en_zh.wav");
    let samples = crate::api::audio_io::load_wav_16khz_mono_f32_v0(
        path,
        "longform seam fixture",
        "longform_en_zh.wav",
    )
    .expect("load fixtures/longform_en_zh.wav");
    let options = LongFormOptions {
        mode: LongFormMode::Energy,
        ..LongFormOptions::default()
    };
    let plan = plan_longform_slices(&samples, 16_000, &options, None).unwrap();
    assert!(
        plan.slices.len() >= 2,
        "69s fixture must slice under the 30s energy window, got {plan:#?}"
    );
    for pair in plan.slices.windows(2) {
        assert!(
            pair[1].content_start_sample < pair[0].content_end_sample,
            "consecutive energy slices must re-read the cut: {pair:#?}"
        );
    }
}
