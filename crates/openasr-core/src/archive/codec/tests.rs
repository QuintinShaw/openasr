use super::*;
use std::io::{Seek, Write};

fn options() -> RecordingOptions {
    RecordingOptions {
        session: "codec-test".into(),
        start_ms: 1_700_000_000_000,
        ..RecordingOptions::default()
    }
}

fn encoded(samples: usize) -> Vec<u8> {
    let mut writer = Stream::new(Vec::new(), Encoder::new(20, false).unwrap()).unwrap();
    for chunk in vec![100i16; samples].chunks(FRAME) {
        let mut frame = [0; FRAME];
        frame[..chunk.len()].copy_from_slice(chunk);
        writer.push(&frame, chunk.len()).unwrap();
    }
    writer.finish().unwrap()
}

#[test]
fn exact_pre_skip_and_end_trim_across_packet_and_page_boundaries() {
    for samples in [1, 215, 216, 217, 319, 320, 321, 7999, 8000, 8001, 16037] {
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&encoded(samples)).unwrap();
        assert_eq!(validated_sample_count(&mut file).unwrap(), samples as u64);
        assert_eq!(recover(&mut file).unwrap(), samples as u64);
        assert_eq!(decode_clip(&mut file).unwrap().len(), samples);
    }
}

#[test]
fn strict_count_rejects_damaged_and_trailing_bytes_without_repair() {
    let bytes = encoded(16000);
    let mut corrupt = bytes.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    let mut trailing = bytes.clone();
    trailing.push(0);
    for damaged in [bytes[..bytes.len() - 1].to_vec(), corrupt, trailing] {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&damaged).unwrap();
        assert!(validated_sample_count(file.as_file_mut()).is_err());
        assert_eq!(std::fs::read(file.path()).unwrap(), damaged);
    }
}

#[test]
fn recovery_discards_torn_or_bad_crc_tail_and_seals_last_page() {
    let bytes = encoded(16000);
    let skip = u16::from_le_bytes([bytes[38], bytes[39]]) as u64;
    let mut file = tempfile::tempfile().unwrap();
    for n in [0, 27, 70, 95] {
        file.rewind().unwrap();
        file.write_all(&bytes[..n]).unwrap();
        assert_eq!(recover(&mut file).unwrap(), 0);
    }
    for torn in [false, true] {
        let mut damaged = bytes.clone();
        if torn {
            damaged.pop();
        } else {
            *damaged.last_mut().unwrap() ^= 1;
        }
        file.rewind().unwrap();
        file.write_all(&damaged).unwrap();
        for _ in 0..2 {
            assert_eq!(recover(&mut file).unwrap(), 16000 - skip / 3);
        }
        assert!(file.metadata().unwrap().len() < damaged.len() as u64);
    }
}

#[test]
fn continuous_rolls_without_gaps_and_decodes_in_process() {
    use crate::audio::{AudioPreparationOptions, prepare_audio_input};
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    let config = RecordingOptions {
        continuous: true,
        dtx: true,
        slice_seconds: 1,
        bitrate_kbps: 16,
        ..options()
    };
    let mut recorder = Recorder::new(archive.clone(), config.clone()).unwrap();
    let mut pcm = vec![0; 32001];
    for (i, sample) in pcm[..8000].iter_mut().enumerate() {
        *sample = ((i as f32 * 0.09).sin() * 10000.) as i16;
    }
    for block in pcm.chunks(137) {
        recorder.push(block).unwrap();
    }
    recorder.finish().unwrap();
    let mut entries = archive.pending(10).unwrap();
    entries.sort_by_key(|e| e.start_ms);
    assert_eq!(entries.len(), 3);
    for (i, e) in entries.iter().enumerate() {
        let path = archive.audio_path(&e.id).unwrap();
        let decoded = decode_clip(&mut std::fs::File::open(path).unwrap()).unwrap();
        assert_eq!(decoded.len(), if i == 2 { 1 } else { 16000 });
        assert_eq!(e.start_ms, config.start_ms + i as i64 * 1000);
        assert_eq!(e.end_ms - e.start_ms, if i == 2 { 1 } else { 1000 });
    }
    let path = archive.audio_path(&entries[0].id).unwrap();
    let prepared = prepare_audio_input(
        path,
        &AudioPreparationOptions::new(crate::BackendKind::Native)
            .with_native_non_wav_conversion(true),
    )
    .unwrap();
    assert!(prepared.samples().unwrap().iter().any(|v| v.abs() > 0.01));
}

#[test]
fn voice_gate_keeps_bounded_history_and_both_margins() {
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    let mut recorder = Recorder::new(archive.clone(), options()).unwrap();
    let silence = vec![0; 32000];
    recorder.push(&silence).unwrap();
    assert!(recorder.stream.is_none());
    assert_eq!(recorder.history.len(), 75);
    let voiced: Vec<_> = (0..16000)
        .map(|i| {
            let phase = i as f32 * 0.07;
            ((phase.sin() + 0.5 * (phase * 3.).sin()) * 10000.) as i16
        })
        .collect();
    recorder.push(&voiced).unwrap();
    recorder.push(&silence).unwrap();
    // A two-second silence separates the speech, but both 1.5 s margins overlap.
    recorder.push(&voiced).unwrap();
    recorder.push(&silence).unwrap();
    recorder.push(&[0; 7]).unwrap();
    recorder.finish().unwrap();
    let entries = archive.pending(10).unwrap();
    assert_eq!(entries.len(), 1);
    let base = options().start_ms;
    assert!((500..=600).contains(&(entries[0].start_ms - base)));
    assert!((7400..=8000).contains(&(entries[0].end_ms - base)));
    let gaps = archive.gaps(base, base + 9000).unwrap();
    assert_eq!(gaps.len(), 2);
    assert_eq!(
        (gaps[0].start_ms, gaps[0].end_ms),
        (base, entries[0].start_ms)
    );
    assert_eq!(
        (gaps[1].start_ms, gaps[1].end_ms),
        (entries[0].end_ms, base + 8001)
    );
    assert!(gaps.iter().all(|g| matches!(g.kind, GapKind::Silence)));
}

#[test]
fn silence_checkpoints_survive_abort_without_claiming_pre_roll() {
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    let config = options();
    let base = config.start_ms;
    let period = SILENCE_CHECKPOINT_MS;
    let mut recorder = Recorder::new(archive.clone(), config.clone()).unwrap();
    let samples = (period + i64::from(config.padding_ms)) as usize * 16;
    recorder.push(&vec![0; samples - 1]).unwrap();
    assert!(archive.gaps(base, base + period).unwrap().is_empty());
    recorder.push(&[0]).unwrap();
    let gaps = archive.gaps(base, base + period).unwrap();
    assert_eq!(gaps.len(), 1);
    assert_eq!((gaps[0].start_ms, gaps[0].end_ms), (base, base + period));
    recorder
        .push(&vec![0; period as usize * 16 + FRAME])
        .unwrap();
    drop(recorder);
    drop(archive);

    let archive = Archive::open(temp.path()).unwrap();
    let gaps = archive.gaps(base, base + 3 * period).unwrap();
    assert_eq!(gaps.len(), 2);
    assert!(gaps.iter().all(|g| matches!(g.kind, GapKind::Silence)));
    assert_eq!(gaps[1].start_ms, gaps[0].end_ms);
    assert_eq!(gaps[1].end_ms, base + 2 * period);
    assert!(archive.pending(10).unwrap().is_empty());
}

#[test]
fn checkpoint_then_quiet_onset_and_speech_roll_without_overlap() {
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    let config = RecordingOptions {
        slice_seconds: 1,
        padding_ms: 2000,
        ..options()
    };
    let base = config.start_ms;
    let onset = SILENCE_CHECKPOINT_MS + i64::from(config.padding_ms);
    let mut recorder = Recorder::new(archive.clone(), config).unwrap();
    recorder.push(&vec![0; onset as usize * 16]).unwrap();
    // A weak lead-in need not trigger the detector to be retained.
    let pcm: Vec<_> = (0..24007)
        .map(|i| {
            let amplitude = if i < 8000 { 20.0 } else { 10000.0 };
            ((i as f32 * 0.07).sin() * amplitude) as i16
        })
        .collect();
    for block in pcm.chunks(137) {
        recorder.push(block).unwrap();
    }
    recorder.finish().unwrap();
    let end = base + onset + 1501;
    let gaps = archive.gaps(base, end).unwrap();
    assert_eq!(gaps[0].end_ms, base + SILENCE_CHECKPOINT_MS);
    let mut cursor = base;
    for gap in gaps {
        assert_eq!(gap.start_ms, cursor);
        assert!(matches!(gap.kind, GapKind::Silence));
        cursor = gap.end_ms;
    }
    assert!(cursor <= base + onset);
    let mut entries = archive.pending(10).unwrap();
    entries.sort_by_key(|entry| entry.start_ms);
    assert!(entries.len() >= 2);
    for entry in entries {
        assert_eq!(entry.start_ms, cursor);
        assert!(entry.end_ms - cursor <= 1000);
        cursor = entry.end_ms;
    }
    assert_eq!(cursor, end);
}

#[test]
fn rejects_invalid_recording_parameters() {
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    for config in [
        RecordingOptions {
            session: " ".into(),
            ..options()
        },
        RecordingOptions {
            start_ms: -1,
            ..options()
        },
        RecordingOptions {
            start_ms: super::super::MAX_MS - 119999,
            ..options()
        },
        RecordingOptions {
            offset_minutes: 841,
            ..options()
        },
        RecordingOptions {
            slice_seconds: 301,
            ..options()
        },
        RecordingOptions {
            bitrate_kbps: 15,
            ..options()
        },
        RecordingOptions {
            bitrate_kbps: 25,
            ..options()
        },
        RecordingOptions {
            slice_seconds: 0,
            ..options()
        },
        RecordingOptions {
            padding_ms: 999,
            ..options()
        },
        RecordingOptions {
            padding_ms: 2001,
            ..options()
        },
        RecordingOptions {
            dtx: true,
            ..options()
        },
    ] {
        assert!(Recorder::new(archive.clone(), config).is_err());
    }
}

#[test]
fn sample_horizon_rejects_whole_block_without_losing_partial_silence() {
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    let end = super::super::MAX_MS;
    let start = end - 1000;
    let mut recorder = Recorder::new(
        archive.clone(),
        RecordingOptions {
            start_ms: start,
            slice_seconds: 1,
            bitrate_kbps: 12,
            ..options()
        },
    )
    .unwrap();
    assert!(archive.deletion_guard().is_err());
    recorder.push(&[0; 15999]).unwrap();
    assert!(recorder.push(&[0; 2]).is_err());
    recorder.push(&[0]).unwrap();
    assert!(recorder.push(&[0]).is_err());
    recorder.finish().unwrap();
    let gaps = archive.gaps(start, end).unwrap();
    assert_eq!(gaps.len(), 1);
    assert_eq!((gaps[0].start_ms, gaps[0].end_ms), (start, end));
    assert!(archive.deletion_guard().is_ok());
}

#[test]
fn dtx_retains_speech_position_after_silence_and_trims_partial_tail() {
    let mut stream = Stream::new(Vec::new(), Encoder::new(12, true).unwrap()).unwrap();
    for _ in 0..100 {
        stream.push(&[0; FRAME], FRAME).unwrap();
    }
    let tone = std::array::from_fn(|i| ((i as f32 * 0.1).sin() * 12000.) as i16);
    for _ in 0..20 {
        stream.push(&tone, FRAME).unwrap();
    }
    stream.push(&[0; FRAME], 23).unwrap();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&stream.finish().unwrap()).unwrap();
    let samples = decode_clip(&mut file).unwrap();
    assert_eq!(samples.len(), 120 * FRAME + 23);
    assert_eq!(
        validated_sample_count(&mut file).unwrap(),
        samples.len() as u64
    );
    let onset = samples
        .iter()
        .position(|v| v.unsigned_abs() > 2000)
        .unwrap();
    assert!(onset.abs_diff(100 * FRAME) < 104, "onset: {onset}");
}

fn encoded_packets(mut encoder: Encoder, pcm: &[i16]) -> Vec<Vec<u8>> {
    pcm.chunks(FRAME)
        .map(|chunk| {
            let mut frame = [0; FRAME];
            frame[..chunk.len()].copy_from_slice(chunk);
            let mut packet = [0; 1276];
            encoder.encode(&frame, &mut packet).unwrap().to_vec()
        })
        .collect()
}

fn voiced_pcm(seconds: usize) -> Vec<i16> {
    (0..seconds * 16000)
        .map(|i| {
            let t = i as f32 / 16000.0;
            let sample = (2.0 * std::f32::consts::PI * 180.0 * t).sin() * 0.5
                + (2.0 * std::f32::consts::PI * 360.0 * t).sin() * 0.3
                + (2.0 * std::f32::consts::PI * 720.0 * t).sin() * 0.2;
            (sample * 12000.0) as i16
        })
        .collect()
}

fn recorder_complexities(config: RecordingOptions) -> (Option<i32>, Option<i32>) {
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    let mut recorder = Recorder::new(archive, config).unwrap();
    let detector = recorder
        .detector
        .as_ref()
        .map(|encoder| encoder.complexity().unwrap());
    recorder.push(&voiced_pcm(2)).unwrap();
    let storage = recorder
        .stream
        .as_ref()
        .map(|stream| stream.encoder_complexity().unwrap());
    (detector, storage)
}

#[test]
fn fast_vad_profile_only_selects_default_20kbps_vad() {
    assert!(options().uses_fast_vad_profile());
    for config in [
        RecordingOptions {
            bitrate_kbps: 12,
            ..options()
        },
        RecordingOptions {
            bitrate_kbps: 16,
            ..options()
        },
        RecordingOptions {
            bitrate_kbps: 24,
            ..options()
        },
        RecordingOptions {
            continuous: true,
            ..options()
        },
        RecordingOptions {
            continuous: true,
            dtx: true,
            ..options()
        },
        RecordingOptions {
            dtx: true,
            ..options()
        },
    ] {
        assert!(!config.uses_fast_vad_profile());
    }
}

#[test]
fn encoder_complexity_matches_profile_and_bypass_modes() {
    assert_eq!(Encoder::detector(true).unwrap().complexity().unwrap(), 0);
    assert_eq!(Encoder::detector(false).unwrap().complexity().unwrap(), 5);
    for (kbps, dtx, reduced, expected) in [
        (20, false, true, 0),
        (20, false, false, 9),
        (20, true, false, 9),
        (12, false, false, 9),
        (16, false, false, 9),
        (24, false, false, 9),
    ] {
        assert_eq!(
            Encoder::recording(kbps, dtx, reduced)
                .unwrap()
                .complexity()
                .unwrap(),
            expected,
            "kbps={kbps} dtx={dtx} reduced={reduced}"
        );
    }
    assert_eq!(Encoder::new(20, false).unwrap().complexity().unwrap(), 9);
    assert_eq!(Encoder::new(20, true).unwrap().complexity().unwrap(), 9);
}

#[test]
fn bypass_modes_keep_default_codestream_and_fast_path_changes_it() {
    let mut pcm = vec![0i16; FRAME * 10];
    pcm.extend(voiced_pcm(1));
    let default_20 = encoded_packets(Encoder::new(20, false).unwrap(), &pcm);
    let bypass_continuous = encoded_packets(Encoder::recording(20, false, false).unwrap(), &pcm);
    assert_eq!(bypass_continuous, default_20);
    let fast_20 = encoded_packets(Encoder::recording(20, false, true).unwrap(), &pcm);
    assert_ne!(fast_20, default_20);
    for (kbps, dtx) in [(12, false), (16, false), (24, false), (20, true)] {
        let expected = encoded_packets(Encoder::new(kbps, dtx).unwrap(), &pcm);
        let actual = encoded_packets(Encoder::recording(kbps, dtx, false).unwrap(), &pcm);
        assert_eq!(actual, expected, "kbps={kbps} dtx={dtx}");
    }
}

#[test]
fn recorder_uses_fast_profile_only_for_default_vad_20kbps() {
    assert_eq!(recorder_complexities(options()), (Some(0), Some(0)));
    assert_eq!(
        recorder_complexities(RecordingOptions {
            continuous: true,
            ..options()
        }),
        (None, Some(9))
    );
    assert_eq!(
        recorder_complexities(RecordingOptions {
            continuous: true,
            dtx: true,
            ..options()
        }),
        (None, Some(9))
    );
    assert_eq!(
        recorder_complexities(RecordingOptions {
            bitrate_kbps: 16,
            ..options()
        }),
        (Some(5), Some(9))
    );
}
