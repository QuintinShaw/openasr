use super::*;
use crate::RealtimeAudioFormat;

type Commit = (u64, u64, String);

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
