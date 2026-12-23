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
        assert_eq!(recover(&mut file).unwrap(), samples as u64);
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
    assert_eq!(recorder.history.len(), 25);
    let voiced: Vec<_> = (0..16000)
        .map(|i| {
            let phase = i as f32 * 0.07;
            ((phase.sin() + 0.5 * (phase * 3.).sin()) * 10000.) as i16
        })
        .collect();
    recorder.push(&voiced).unwrap();
    recorder.push(&silence).unwrap();
    recorder.finish().unwrap();
    let entries = archive.pending(10).unwrap();
    assert_eq!(entries.len(), 1);
    let base = options().start_ms;
    assert!((1500..=1600).contains(&(entries[0].start_ms - base)));
    assert!((3400..=4000).contains(&(entries[0].end_ms - base)));
}

#[test]
fn rejects_invalid_recording_parameters() {
    let temp = tempfile::tempdir().unwrap();
    let archive = Archive::open(temp.path()).unwrap();
    for config in [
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
            padding_ms: 499,
            ..options()
        },
        RecordingOptions {
            padding_ms: 1001,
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
