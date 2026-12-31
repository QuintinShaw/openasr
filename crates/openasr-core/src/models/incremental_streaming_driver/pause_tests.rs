use super::*;
use crate::RealtimeAudioFormat;

type Commit = (u64, u64, String);

#[test]
fn no_space_prompt_is_bounded() {
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "test",
        "test",
        "utt",
        "seg",
        0,
        Box::new(|_, _, _| unreachable!()),
    )
    .with_partial_prompt_tail_words(Some(32));
    let tokens = (0..=u8::MAX)
        .map(|byte| {
            (
                crate::models::gpt2_bpe::bytes_to_unicode(&[byte]),
                u32::from(byte),
            )
        })
        .collect();
    for text in ["中文".repeat(100), "日本語".repeat(100)] {
        driver.prompt_context = text.clone();
        let tail = driver.partial_prompt_tail().unwrap();
        assert!(tail.len() <= STREAMING_PROMPT_TAIL_TOKEN_LIMIT);
        assert!(tail.chars().count() > 32);
        assert!(text.ends_with(&tail));
        let encoded = crate::models::gpt2_bpe::encode_prompt_text(
            &tail,
            &tokens,
            &Default::default(),
            "test",
        )
        .unwrap();
        assert!(encoded.len() <= STREAMING_PROMPT_TAIL_TOKEN_LIMIT);
    }
    let english = std::iter::repeat_n("cat", 32).collect::<Vec<_>>().join(" ");
    driver.prompt_context = english.clone();
    assert_eq!(
        driver.partial_prompt_tail().as_deref(),
        Some(english.as_str())
    );
}

#[test]
fn continuous_audio_is_finally_decoded_without_loss() {
    use std::sync::{Arc, Mutex};
    for window in [1_000, 30_000] {
        let decoded = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&decoded);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "test",
            "test",
            "utt",
            "seg",
            0,
            Box::new(move |audio, _, kind| {
                if kind == StreamingDecodeKind::Final {
                    captured
                        .lock()
                        .unwrap()
                        .extend(audio.samples_f32.iter().map(|v| (v * 32768.0) as i16));
                }
                Ok(StreamingDecodeOutput {
                    transcription: Transcription {
                        text: "speech".into(),
                        ..Default::default()
                    },
                })
            }),
        )
        .with_partial_results(false)
        .with_partial_window_ms(window);
        let mut expected = Vec::new();
        for seq in 0..3_100u64 {
            let samples = vec![1000 + (seq % 100) as i16; 320];
            expected.extend_from_slice(&samples);
            driver
                .push_audio(
                    RealtimeAudioFrame::new(
                        seq,
                        seq * 20,
                        RealtimeAudioFormat::pcm16_mono_16khz(),
                        samples,
                    )
                    .unwrap(),
                )
                .unwrap();
            driver.settle_segments().unwrap();
            assert!(driver.buffer.sample_count() < window as usize * SAMPLES_PER_MS_16KHZ);
        }
        driver.finish_updates().unwrap();
        assert_eq!(*decoded.lock().unwrap(), expected);
    }
}

#[test]
fn tiny_envelope_fallback_selects_the_quietest_available_region() {
    let mut samples = vec![2_000; 18 * SAMPLES_PER_MS_16KHZ];
    samples[13 * SAMPLES_PER_MS_16KHZ..15 * SAMPLES_PER_MS_16KHZ].fill(0);
    assert_eq!(
        fallback_cut(&samples, samples.len(), 0),
        Some(14 * SAMPLES_PER_MS_16KHZ)
    );
}

#[test]
fn fallback_selects_lowest_allowed_energy_window() {
    let mut samples = vec![2_000; 900 * SAMPLES_PER_MS_16KHZ];
    samples[650 * SAMPLES_PER_MS_16KHZ..690 * SAMPLES_PER_MS_16KHZ].fill(0);
    samples[850 * SAMPLES_PER_MS_16KHZ..890 * SAMPLES_PER_MS_16KHZ].fill(0);
    assert_eq!(
        fallback_cut(&samples, samples.len(), 200 * SAMPLES_PER_MS_16KHZ),
        Some(670 * SAMPLES_PER_MS_16KHZ)
    );
}

#[test]
fn forced_cut_keeps_both_sides_above_encoder_minimum() {
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "test",
        "test",
        "utt",
        "seg",
        0,
        Box::new(|_, _, _| {
            Ok(StreamingDecodeOutput {
                transcription: Transcription {
                    text: "speech".into(),
                    ..Default::default()
                },
            })
        }),
    )
    .with_partial_window_ms(1_000)
    .with_minimum_encodable_samples(3_200);
    let mut finals = Vec::new();
    for seq in 0..45u64 {
        let pcm = if seq >= 42 { 0 } else { 2000 };
        let frame = RealtimeAudioFrame::new(
            seq,
            seq * 20,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            vec![pcm; 320],
        )
        .unwrap();
        finals.extend(driver.push_audio(frame).unwrap());
    }
    assert!(!finals.is_empty());
    let cut_ms = match &finals[0] {
        GgmlAsrStreamingTranscriptUpdate::Final(u) => u.end_ms,
        _ => panic!("expected final"),
    };
    assert!(cut_ms * SAMPLES_PER_MS_16KHZ as u64 >= 3_200);
    assert!(driver.buffer.sample_count() >= 3_200);
}

// Two sound regions with a repeated word at the join. The second region's
// text also tells us whether the committed prompt was actually carried over.
fn run_schedule(
    regions: &[(u64, i16)],
    latencies: &[u64],
    poll_every: u64,
    carry_prompt: bool,
) -> (Vec<Commit>, usize) {
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "pause-test",
        crate::QWEN3_ASR_GGML_ADAPTER_ID,
        "utt",
        "seg",
        0,
        Box::new(|audio, prompt, _| {
            let has = |pcm: i16| audio.samples_f32.contains(&(f32::from(pcm) / 32768.0));
            let text = match (has(2000), has(4000), prompt) {
                (true, true, _) => "whole word whole word continued",
                (true, false, _) => "whole word",
                (false, true, Some("whole word")) => "whole word continued with prompt",
                (false, true, None) => "whole word continued",
                (false, false, _) => "",
                other => panic!("unexpected decode input: {other:?}"),
            };
            Ok(StreamingDecodeOutput {
                transcription: Transcription {
                    text: text.into(),
                    ..Default::default()
                },
            })
        }),
    )
    .with_partial_cadence(150)
    .with_partial_window_ms(30_000)
    .with_partial_prompt_tail_words(carry_prompt.then_some(32));
    let mut finals = Vec::new();
    let mut record = |updates: Vec<_>| {
        for update in updates {
            if let GgmlAsrStreamingTranscriptUpdate::Final(update) = update {
                finals.push((update.start_ms, update.end_ms, update.text));
            }
        }
    };
    let mut seq = 0u64;
    let mut display_decodes = 0;
    for &(ms, pcm) in regions {
        for _ in 0..ms / 20 {
            let frame = RealtimeAudioFrame::new(
                seq,
                seq * 20,
                RealtimeAudioFormat::pcm16_mono_16khz(),
                vec![pcm; 320],
            )
            .unwrap();
            driver.push_audio(frame).unwrap();
            seq += 1;
            if seq.is_multiple_of(poll_every) {
                record(
                    driver
                        .poll_with_elapsed_ms(|_| {
                            let latency = latencies[display_decodes % latencies.len()];
                            display_decodes += 1;
                            latency
                        })
                        .unwrap(),
                );
            }
        }
    }
    record(driver.settle_segments().unwrap());
    record(driver.finish_updates().unwrap());
    (finals, display_decodes)
}

#[test]
fn noisy_long_stream_covers_every_sample_independent_of_poll_cost() {
    use std::sync::{Arc, Mutex};
    fn run(latencies: &[u64], every: u64) -> (Vec<Commit>, Vec<i16>, Vec<i16>) {
        let decoded = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&decoded);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "noise",
            "noise",
            "utt",
            "seg",
            0,
            Box::new(move |audio, _, kind| {
                if kind == StreamingDecodeKind::Final {
                    captured
                        .lock()
                        .unwrap()
                        .extend(audio.samples_f32.iter().map(|v| (v * 32768.0) as i16));
                }
                Ok(StreamingDecodeOutput {
                    transcription: Transcription {
                        text: "speech".into(),
                        ..Default::default()
                    },
                })
            }),
        )
        .with_partial_window_ms(30_000)
        .with_partial_cadence(250)
        .with_first_partial_audio_ms(800);
        let mut expected = Vec::new();
        let mut finals = Vec::new();
        let mut count = 0usize;
        for seq in 0..3_100u64 {
            let samples: Vec<i16> = (0..320u64)
                .map(|i| {
                    let n = seq * 320 + i;
                    // A continuous high-level component plus deterministic stable noise.
                    let speech = if (n / 8) % 2 == 0 { 1800 } else { -1800 };
                    let noise = ((n.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) >> 8) % 401)
                        as i16
                        - 200;
                    speech + noise
                })
                .collect();
            expected.extend_from_slice(&samples);
            let frame = RealtimeAudioFrame::new(
                seq,
                seq * 20,
                RealtimeAudioFormat::pcm16_mono_16khz(),
                samples,
            )
            .unwrap();
            let mut updates = driver.push_audio(frame).unwrap();
            if seq.is_multiple_of(every) {
                updates.extend(
                    driver
                        .poll_with_elapsed_ms(|_| {
                            let n = latencies[count % latencies.len()];
                            count += 1;
                            n
                        })
                        .unwrap(),
                );
            }
            for update in updates {
                if let GgmlAsrStreamingTranscriptUpdate::Final(u) = update {
                    finals.push((u.start_ms, u.end_ms, u.text));
                }
            }
        }
        finals.extend(
            driver
                .settle_segments()
                .unwrap()
                .into_iter()
                .filter_map(|u| match u {
                    GgmlAsrStreamingTranscriptUpdate::Final(u) => {
                        Some((u.start_ms, u.end_ms, u.text))
                    }
                    _ => None,
                }),
        );
        driver.finalize_reuse = None;
        finals.extend(
            driver
                .finish_updates()
                .unwrap()
                .into_iter()
                .filter_map(|u| match u {
                    GgmlAsrStreamingTranscriptUpdate::Final(u) => {
                        Some((u.start_ms, u.end_ms, u.text))
                    }
                    _ => None,
                }),
        );
        let actual = decoded.lock().unwrap().clone();
        (finals, actual, expected)
    }
    let fast = run(&[0], 1);
    let slow = run(&[900], 1);
    let jitter = run(&[0, 1500, 14], 17);
    let no_polls = run(&[0], u64::MAX);
    assert_eq!(fast.0, slow.0);
    assert_eq!(fast.0, jitter.0);
    assert_eq!(fast.0, no_polls.0);
    assert_eq!(fast.1, fast.2);
    assert_eq!(slow.1, slow.2);
    assert_eq!(jitter.1, jitter.2);
    assert_eq!(no_polls.1, no_polls.2);
}

#[test]
fn moderate_speech_energy_dips_are_not_pauses() {
    for amplitude in [2_000, 1_400] {
        let mut samples = vec![4_000; 3_200 * SAMPLES_PER_MS_16KHZ];
        samples.extend(vec![amplitude; 300 * SAMPLES_PER_MS_16KHZ]);
        samples.extend(vec![4_000; 100 * SAMPLES_PER_MS_16KHZ]);
        assert_eq!(CommitPauseScan::default().next_cut(&samples), None);
    }
}

#[test]
fn elevated_noise_floor_produces_a_pause() {
    let mut scan = CommitPauseScan::default();
    let mut samples = vec![4000; 12_400 * SAMPLES_PER_MS_16KHZ];
    samples.extend(vec![300; 240 * SAMPLES_PER_MS_16KHZ]);
    samples.extend(vec![4000; 100 * SAMPLES_PER_MS_16KHZ]);
    assert_eq!(scan.next_cut(&samples), Some(12_520 * SAMPLES_PER_MS_16KHZ));
    let mut with_initial_silence = vec![0; 100 * SAMPLES_PER_MS_16KHZ];
    with_initial_silence.extend(samples);
    assert_eq!(
        CommitPauseScan::default().next_cut(&with_initial_silence),
        Some(12_620 * SAMPLES_PER_MS_16KHZ)
    );
}

#[test]
fn unresolved_early_pause_does_not_hide_a_later_long_segment_pause() {
    fn run(poll: bool) -> Vec<Commit> {
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "test",
            "test",
            "utt",
            "seg",
            0,
            Box::new(|_, _, _| {
                Ok(StreamingDecodeOutput {
                    transcription: Transcription {
                        text: "speech".into(),
                        ..Default::default()
                    },
                })
            }),
        );
        let mut pcm = vec![2000; 160];
        pcm.extend(vec![0; 12]);
        pcm.extend(vec![2000; 5]);
        for _ in 0..40 {
            pcm.extend(vec![0; 10]);
            pcm.push(2000);
        }
        pcm.extend(vec![0; 12]);
        pcm.extend(vec![2000; 2]);
        let mut finals = Vec::new();
        for (seq, value) in pcm.into_iter().enumerate() {
            let frame = RealtimeAudioFrame::new(
                seq as u64,
                seq as u64 * 20,
                RealtimeAudioFormat::pcm16_mono_16khz(),
                vec![value; 320],
            )
            .unwrap();
            let mut updates = driver.push_audio(frame).unwrap();
            if poll {
                updates.extend(driver.settle_segments().unwrap());
            }
            finals.extend(updates.into_iter().filter_map(|u| match u {
                GgmlAsrStreamingTranscriptUpdate::Final(u) => Some((u.start_ms, u.end_ms, u.text)),
                _ => None,
            }));
        }
        finals.extend(
            driver
                .settle_segments()
                .unwrap()
                .into_iter()
                .filter_map(|u| match u {
                    GgmlAsrStreamingTranscriptUpdate::Final(u) => {
                        Some((u.start_ms, u.end_ms, u.text))
                    }
                    _ => None,
                }),
        );
        finals
    }
    let fast = run(true);
    assert!(!fast.is_empty());
    assert!(fast[0].1 >= 12_000);
    assert_eq!(fast, run(false));
}

#[test]
fn uncommitted_sentence_probes_are_throttled_in_audio_time() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = std::sync::Arc::new(AtomicUsize::new(0));
    let captured = std::sync::Arc::clone(&calls);
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "test",
        "test",
        "utt",
        "seg",
        0,
        Box::new(move |_, _, _| {
            captured.fetch_add(1, Ordering::SeqCst);
            Ok(StreamingDecodeOutput {
                transcription: Transcription {
                    text: "no terminal mark".into(),
                    ..Default::default()
                },
            })
        }),
    );
    let mut seq = 0u64;
    for (ms, pcm) in [(3200, 2000), (240, 0), (2000, 2000), (240, 0), (2000, 2000)] {
        for _ in 0..ms / 20 {
            let frame = RealtimeAudioFrame::new(
                seq,
                seq * 20,
                RealtimeAudioFormat::pcm16_mono_16khz(),
                vec![pcm; 320],
            )
            .unwrap();
            driver.push_audio(frame).unwrap();
            driver.settle_segments().unwrap();
            seq += 1;
        }
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn disabled_partials_skip_short_sentence_probes() {
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let captured = std::sync::Arc::clone(&calls);
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "test",
        "test",
        "utt",
        "seg",
        0,
        Box::new(move |_, _, _| {
            captured.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(StreamingDecodeOutput {
                transcription: Transcription {
                    text: "Sentence.".into(),
                    ..Default::default()
                },
            })
        }),
    )
    .with_partial_results(false);
    for seq in 0..300u64 {
        let pcm = if (160..172).contains(&seq) { 0 } else { 2000 };
        let frame = RealtimeAudioFrame::new(
            seq,
            seq * 20,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            vec![pcm; 320],
        )
        .unwrap();
        assert!(driver.push_audio(frame).unwrap().is_empty());
        assert!(driver.settle_segments().unwrap().is_empty());
    }
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(!driver.finish_updates().unwrap().is_empty());
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
fn sentence_commits_ignore_poll_latency_and_spacing() {
    fn run(latencies: &[u64], every: u64) -> Vec<Commit> {
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "test",
            "test",
            "utt",
            "seg",
            0,
            Box::new(|audio, _, _| {
                let first = audio.samples_f32.contains(&(2000.0 / 32768.0));
                Ok(StreamingDecodeOutput {
                    transcription: Transcription {
                        text: if first { "First." } else { "Second." }.into(),
                        ..Default::default()
                    },
                })
            }),
        )
        .with_partial_cadence(150);
        let mut finals = Vec::new();
        let mut count = 0usize;
        let mut seq = 0u64;
        for (ms, pcm) in [(3200, 2000), (240, 0), (3000, 4000), (240, 0), (2000, 2000)] {
            for _ in 0..ms / 20 {
                let frame = RealtimeAudioFrame::new(
                    seq,
                    seq * 20,
                    RealtimeAudioFormat::pcm16_mono_16khz(),
                    vec![pcm; 320],
                )
                .unwrap();
                let mut updates = driver.push_audio(frame).unwrap();
                seq += 1;
                if seq.is_multiple_of(every) {
                    updates.extend(
                        driver
                            .poll_with_elapsed_ms(|_| {
                                let result = latencies[count % latencies.len()];
                                count += 1;
                                result
                            })
                            .unwrap(),
                    );
                }
                finals.extend(updates.into_iter().filter_map(|u| match u {
                    GgmlAsrStreamingTranscriptUpdate::Final(u) => {
                        Some((u.start_ms, u.end_ms, u.text))
                    }
                    _ => None,
                }));
            }
        }
        finals.extend(
            driver
                .settle_segments()
                .unwrap()
                .into_iter()
                .filter_map(|u| match u {
                    GgmlAsrStreamingTranscriptUpdate::Final(u) => {
                        Some((u.start_ms, u.end_ms, u.text))
                    }
                    _ => None,
                }),
        );
        finals.extend(
            driver
                .finish_updates()
                .unwrap()
                .into_iter()
                .filter_map(|u| match u {
                    GgmlAsrStreamingTranscriptUpdate::Final(u) => {
                        Some((u.start_ms, u.end_ms, u.text))
                    }
                    _ => None,
                }),
        );
        finals
    }
    let fast = run(&[0], 1);
    assert!(fast.len() >= 2);
    assert_eq!(fast, run(&[900], 1));
    assert_eq!(fast, run(&[0, 1500, 12], 17));
    assert_eq!(fast, run(&[0], u64::MAX));
}

#[test]
fn sentence_cut_waits_for_enough_following_speech_not_just_silence() {
    use std::sync::{Arc, Mutex};
    let decoded = Arc::new(Mutex::new(Vec::new()));
    let captured = Arc::clone(&decoded);
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "test",
        "test",
        "utt",
        "seg",
        0,
        Box::new(move |audio, _, kind| {
            if kind == StreamingDecodeKind::Final {
                captured
                    .lock()
                    .unwrap()
                    .extend(audio.samples_f32.iter().map(|v| (v * 32768.0) as i16));
            }
            Ok(StreamingDecodeOutput {
                transcription: Transcription {
                    text: "Sentence.".into(),
                    ..Default::default()
                },
            })
        }),
    );
    let mut expected = Vec::new();
    for seq in 0..275u64 {
        let pcm = if (160..172).contains(&seq) || seq >= 177 {
            0
        } else {
            2000
        };
        let samples = vec![pcm; 320];
        expected.extend_from_slice(&samples);
        let frame = RealtimeAudioFrame::new(
            seq,
            seq * 20,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            samples,
        )
        .unwrap();
        driver.push_audio(frame).unwrap();
        driver.settle_segments().unwrap();
    }
    driver.finish_updates().unwrap();
    assert_eq!(*decoded.lock().unwrap(), expected);
}

#[test]
fn sentence_cut_does_not_strand_a_short_tail() {
    use std::sync::{Arc, Mutex};
    for (poll, minimum) in [(false, 0), (true, 0), (false, 8_000), (true, 8_000)] {
        let decoded = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&decoded);
        let mut driver = IncrementalStreamingTranscriptDriver::new(
            "test",
            "test",
            "utt",
            "seg",
            0,
            Box::new(move |audio, _, kind| {
                if kind == StreamingDecodeKind::Final {
                    captured
                        .lock()
                        .unwrap()
                        .extend(audio.samples_f32.iter().map(|v| (v * 32768.0) as i16));
                }
                Ok(StreamingDecodeOutput {
                    transcription: Transcription {
                        text: "Sentence.".into(),
                        ..Default::default()
                    },
                })
            }),
        )
        .with_minimum_encodable_samples(minimum);
        let mut expected = Vec::new();
        for seq in 0..177u64 {
            let pcm = if (160..172).contains(&seq) { 0 } else { 2000 };
            let samples = vec![pcm; 320];
            expected.extend_from_slice(&samples);
            let frame = RealtimeAudioFrame::new(
                seq,
                seq * 20,
                RealtimeAudioFormat::pcm16_mono_16khz(),
                samples,
            )
            .unwrap();
            driver.push_audio(frame).unwrap();
            if poll {
                driver.settle_segments().unwrap();
            }
        }
        driver.settle_segments().unwrap();
        driver.finish_updates().unwrap();
        assert_eq!(*decoded.lock().unwrap(), expected);
    }
}

#[test]
fn short_confirmed_valley_can_finalize_a_sentence() {
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "test",
        "test",
        "utt",
        "seg",
        0,
        Box::new(|_, _, _| {
            Ok(StreamingDecodeOutput {
                transcription: Transcription {
                    text: "First sentence.".into(),
                    ..Default::default()
                },
            })
        }),
    );
    let mut finals = Vec::new();
    for seq in 0..541u64 {
        let value = if (320..341).contains(&seq) { 0 } else { 2000 };
        let frame = RealtimeAudioFrame::new(
            seq,
            seq * 10,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            vec![value; 160],
        )
        .unwrap();
        finals.extend(driver.push_audio(frame).unwrap());
        finals.extend(driver.settle_segments().unwrap());
    }
    let end = finals.iter().find_map(|u| match u {
        GgmlAsrStreamingTranscriptUpdate::Final(u) => Some(u.end_ms),
        _ => None,
    });
    assert_eq!(end, Some(3_305));
}

#[test]
fn long_segment_still_requires_a_240ms_valley() {
    let mut samples = vec![2000; 12_000 * SAMPLES_PER_MS_16KHZ];
    samples.extend(vec![0; 210 * SAMPLES_PER_MS_16KHZ]);
    samples.extend(vec![2000; 100 * SAMPLES_PER_MS_16KHZ]);
    assert_eq!(CommitPauseScan::default().next_cut(&samples), None);
}

#[test]
fn sentence_punctuation_commits_before_twelve_seconds() {
    let lengths = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = std::sync::Arc::clone(&lengths);
    let mut driver = IncrementalStreamingTranscriptDriver::new(
        "test",
        "test",
        "utt",
        "seg",
        0,
        Box::new(move |audio, _, _| {
            captured.lock().unwrap().push(audio.samples_f32.len());
            Ok(StreamingDecodeOutput {
                transcription: Transcription {
                    text: "First sentence.".into(),
                    ..Default::default()
                },
            })
        }),
    );
    let mut finals = Vec::new();
    for seq in 0..260u64 {
        let pcm = if (160..172).contains(&seq) { 0 } else { 2000 };
        let frame = RealtimeAudioFrame::new(
            seq,
            seq * 20,
            RealtimeAudioFormat::pcm16_mono_16khz(),
            vec![pcm; 320],
        )
        .unwrap();
        finals.extend(driver.push_audio(frame).unwrap());
        finals.extend(driver.settle_segments().unwrap());
    }
    assert!(
        finals
            .iter()
            .any(|u| matches!(u, GgmlAsrStreamingTranscriptUpdate::Final(_)))
    );
    assert_eq!(*lengths.lock().unwrap(), vec![3_320 * SAMPLES_PER_MS_16KHZ]);
}

#[test]
fn acoustic_commits_ignore_decode_cost_and_poll_spacing() {
    let run = |elapsed, poll_every| {
        run_schedule(
            &[(12_400, 2000), (240, 0), (1_000, 4000)],
            elapsed,
            poll_every,
            false,
        )
    };
    let (fast, fast_decodes) = run(&[0], 1);
    let (slow, slow_decodes) = run(&[780], 1);
    let (jitter, _) = run(&[3, 590, 1500, 0], 17);
    let (no_polls, _) = run(&[0], u64::MAX);
    assert_eq!(fast, slow);
    assert_eq!(fast, jitter);
    assert_eq!(fast, no_polls);
    assert!(slow_decodes < fast_decodes);
    assert_eq!(
        fast,
        vec![
            (0, 12_520, "whole word".into()),
            (12_520, 13_640, "whole word continued".into()),
        ]
    );
}

#[test]
fn threshold_and_quiet_lookahead_are_sample_exact() {
    for (regions, expected_cut) in [
        (vec![(11_860, 2000), (240, 0), (1_000, 4000)], None),
        (vec![(11_880, 2000), (220, 0), (1_000, 4000)], None),
        (vec![(11_880, 2000), (240, 0), (1_000, 4000)], Some(12_000)),
        (vec![(12_000, 2000), (3_000, 4000)], None),
    ] {
        let (fast, _) = run_schedule(&regions, &[0], 1, false);
        let (slow, _) = run_schedule(&regions, &[900], 1, false);
        let (jitter, _) = run_schedule(&regions, &[15, 1400, 10], 11, false);
        assert_eq!(fast, slow);
        assert_eq!(fast, jitter);
        if let Some(cut) = expected_cut {
            assert_eq!(fast.len(), 2);
            assert_eq!(fast[0], (0, cut, "whole word".into()));
            assert_eq!(fast[1].2, "whole word continued");
        } else {
            assert_eq!(fast.len(), 1);
            assert_eq!(fast[0].2, "whole word whole word continued");
        }
    }
}

#[test]
fn silence_does_not_create_a_commit() {
    for latencies in [&[0][..], &[940], &[0, 1500, 12]] {
        let (commits, _) = run_schedule(&[(15_000, 0)], latencies, 5, true);
        assert!(commits.is_empty());
    }
}

#[test]
fn trailing_quiet_does_not_turn_a_hard_end_into_a_soft_commit() {
    let regions = [(12_400, 2000), (600, 0)];
    let (commits, _) = run_schedule(&regions, &[0, 800, 5], 1, true);
    assert_eq!(commits, [(0, 13_000, "whole word".into())]);
}

#[test]
fn continuation_prompt_comes_from_exact_commit_decode() {
    let regions = [(12_400, 2000), (240, 0), (1_000, 4000)];
    let (fast, _) = run_schedule(&regions, &[0], 1, true);
    let (slow, _) = run_schedule(&regions, &[1500], 1, true);
    let (jitter, _) = run_schedule(&regions, &[0, 450, 75, 1000], 41, true);
    assert_eq!(fast, slow);
    assert_eq!(fast, jitter);
    assert_eq!(fast[1].2, "whole word continued with prompt");
}
