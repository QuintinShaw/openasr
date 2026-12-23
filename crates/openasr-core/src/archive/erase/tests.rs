use super::*;
use crate::archive::{Gap, GapKind, Query, Recorder, RecordingOptions};

fn record(a: &Archive, track: Track) -> String {
    let mut recorder = Recorder::new(
        a.clone(),
        RecordingOptions {
            start_ms: 1000,
            offset_minutes: 60,
            track,
            session: "test".into(),
            continuous: true,
            ..RecordingOptions::default()
        },
    )
    .unwrap();
    let mut pcm = vec![0; 16003];
    for (i, sample) in pcm[..6000].iter_mut().enumerate() {
        *sample = ((i as f32 * 0.1).sin() * 12000.) as i16;
    }
    recorder.push(&pcm).unwrap();
    recorder.finish().unwrap();
    a.query(&Query {
        track: Some(track),
        ..Query::default()
    })
    .unwrap()
    .remove(0)
    .id
}

#[test]
fn both_tracks_split_at_samples_and_old_lease_cannot_refill_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let mic = record(&a, Track::Mic);
    let system = record(&a, Track::System);
    let path = a.audio_path(&mic).unwrap();
    a.complete(&mic, "discarded", Some("speaker")).unwrap();
    let lease = a.claim(3000, 60000).unwrap().unwrap();
    assert_eq!(lease.entry.id, system);
    a.record_gap(&Gap {
        session: "other".into(),
        track: Track::System,
        start_ms: 900,
        end_ms: 2100,
        kind: GapKind::Device,
    })
    .unwrap();
    assert_eq!(a.delete_window(1401, 1799).unwrap(), 2);
    assert!(!path.exists());
    let reopened = Archive::open(dir.path()).unwrap();
    assert!(a.commit(&lease, 3001, "late", None).is_err());
    assert!(reopened.complete(&mic, "late", None).is_err());
    assert!(
        reopened
            .query(&Query {
                keyword: Some("discarded".into()),
                ..Query::default()
            })
            .unwrap()
            .is_empty()
    );
    assert_eq!(reopened.pending(10).unwrap().len(), 4);
    for track in [Track::Mic, Track::System] {
        let entries = reopened
            .query(&Query {
                track: Some(track),
                ..Query::default()
            })
            .unwrap();
        assert_eq!(entries.len(), 2);
        for (entry, (start, end, len)) in
            entries.iter().zip([(1000, 1401, 6416), (1799, 2001, 3219)])
        {
            assert_eq!((entry.start_ms, entry.end_ms), (start, end));
            assert_eq!(entry.session, "test");
            assert_eq!(entry.offset_minutes, 60);
            assert!(entry.text.is_none() && entry.speaker.is_none());
            let pcm = decode_clip(&reopened.audio_path(&entry.id).unwrap()).unwrap();
            assert_eq!(pcm.len(), len);
            assert_eq!(pcm.iter().any(|s| s.unsigned_abs() > 1000), start == 1000);
        }
    }
    let mut gaps: Vec<_> = reopened
        .gaps(0, 3000)
        .unwrap()
        .into_iter()
        .map(|g| (g.start_ms, g.end_ms))
        .collect();
    gaps.sort_unstable();
    assert_eq!(gaps, [(900, 1401), (1799, 2100)]);
    assert_eq!(reopened.delete_window(1401, 1799).unwrap(), 0);
}

#[test]
fn recorder_blocks_erasure_even_before_first_frame() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = record(&a, Track::System);
    let recorder = Recorder::new(a.clone(), RecordingOptions::default()).unwrap();
    assert!(a.delete_segment(&id).is_err());
    assert!(a.delete_window(0, 3000).is_err());
    recorder.finish().unwrap();
    a.delete_segment(&id).unwrap();
    assert!(a.pending(10).unwrap().is_empty());
}

#[test]
fn reclaim_between_staging_and_publication_cannot_resurrect_audio() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let b = Archive::open(dir.path()).unwrap();
    let id = record(&a, Track::Mic);
    {
        let _guard = a.deletion_guard().unwrap();
        let sources = a.boundaries(1500, 3000).unwrap();
        let mut clips = Vec::new();
        a.clip_boundary(&sources[0], 1500, 3000, &mut clips)
            .unwrap();
        assert_eq!(b.pending(10).unwrap().len(), 1);
        b.complete(&id, "verified", None).unwrap();
        b.reclaim(&id).unwrap();
        assert!(a.publish_erasure(1500, 3000, &sources, &clips).is_err());
        // Simulate a crash before staged cleanup.
    }
    let reopened = Archive::open(dir.path()).unwrap();
    assert!(reopened.delete_window(1500, 3000).is_err());
    let entries = reopened.query(&Query::default()).unwrap();
    assert_eq!(entries.len(), 1);
    assert!(!entries[0].audio_available);
    assert_eq!(entries[0].text.as_deref(), Some("verified"));
    assert_eq!(reopened.delete_window(1000, 2001).unwrap(), 1);
    assert!(reopened.query(&Query::default()).unwrap().is_empty());
}

#[test]
fn interrupted_recording_is_reconciled_before_window_selection() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let mut file = a.begin_audio("test", Track::Mic, 1000, 0).unwrap();
    codec::encode_clip(&mut file, &[123; 16000]).unwrap();
    drop(file);
    assert_eq!(a.delete_window(1000, 1500).unwrap(), 1);
    let entries = Archive::open(dir.path()).unwrap().pending(10).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!((entries[0].start_ms, entries[0].end_ms), (1500, 2000));
}
