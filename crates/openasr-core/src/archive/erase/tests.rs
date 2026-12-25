use super::*;
use crate::archive::{ArchiveError, Gap, GapKind, Query, Recorder, RecordingOptions};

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
        let sources = boundaries(&a.connect(false).unwrap(), 1500, 3000, 0, true).unwrap();
        let clips = a.clip_boundary(&sources[0], 1500, 3000).unwrap();
        assert_eq!(b.pending(10).unwrap().len(), 1);
        b.complete(&id, "verified", None).unwrap();
        b.reclaim(&id).unwrap();
        assert!(
            a.publish_erasure(1500, 3000, sources.len(), clips, false)
                .is_err()
        );
        // Simulate a crash before staged cleanup.
    }
    let reopened = Archive::open(dir.path()).unwrap();
    assert!(matches!(
        reopened.delete_window(1500, 3000),
        Err(ArchiveError::TextExpansionRequired {
            indivisible_segments: 1,
            crossing_spans: 0
        })
    ));
    assert_eq!(
        reopened.query(&Query::default()).unwrap()[0]
            .text
            .as_deref(),
        Some("verified")
    );
    let report = reopened
        .delete_window_allow_text_expansion(1500, 3000)
        .unwrap();
    assert_eq!(report.affected_segments, 1);
    assert_eq!(report.indivisible_segments, 1);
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

fn span(start_ms: i64, end_ms: i64, text: &str) -> crate::archive::TextSpan {
    crate::archive::TextSpan {
        start_ms,
        end_ms,
        text: text.into(),
    }
}

#[test]
fn reclaimed_units_survive_only_outside_window_and_rebase_on_repeat() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = record(&a, Track::Mic);
    let lease = a.claim(3000, 60000).unwrap().unwrap();
    let spans = [
        span(10, 200, "甲"),
        span(200, 401, "hidden"),
        span(401, 700, "gone"),
        span(700, 800, "乙"),
        span(850, 1001, "丙"),
    ];
    a.commit_timed(&lease, 3001, "甲hiddengone乙丙", Some("speaker"), &spans)
        .unwrap();
    a.reclaim(&id).unwrap();
    let system = record(&a, Track::System);
    let day = dir.path().join("markdown/1970-01-01.md");
    let before = std::fs::read(&day).unwrap();
    assert!(matches!(
        a.delete_window_report(1300, 1700),
        Err(ArchiveError::TextExpansionRequired {
            indivisible_segments: 0,
            crossing_spans: 1
        })
    ));
    let reopened = Archive::open(dir.path()).unwrap();
    assert_eq!(std::fs::read(&day).unwrap(), before);
    assert_eq!(reopened.pending(10).unwrap()[0].id, system);
    assert!(reopened.audio_path(&system).unwrap().is_file());
    assert_eq!(reopened.query(&Query::default()).unwrap().len(), 2);
    assert_eq!(
        reopened
            .query(&Query {
                id: Some(id),
                ..Default::default()
            })
            .unwrap()[0]
            .text
            .as_deref(),
        Some("甲hiddengone乙丙")
    );
    let report = a.delete_window_allow_text_expansion(1300, 1700).unwrap();
    assert_eq!(
        report,
        ErasureReport {
            affected_segments: 2,
            indivisible_segments: 0,
            crossing_spans: 1
        }
    );
    let a = Archive::open(dir.path()).unwrap();
    assert_eq!(a.pending(10).unwrap().len(), 2);
    let query = Query {
        track: Some(Track::Mic),
        ..Query::default()
    };
    let entries = a.query(&query).unwrap();
    assert_eq!(entries.len(), 2);
    for (entry, (start, end, text)) in entries
        .iter()
        .zip([(1010, 1200, "甲"), (1700, 2001, "乙丙")])
    {
        assert_eq!((entry.start_ms, entry.end_ms), (start, end));
        assert_eq!(entry.text.as_deref(), Some(text));
        assert_eq!(entry.speaker.as_deref(), Some("speaker"));
        assert_eq!(entry.verified_ms, Some(3001));
        assert!(!entry.audio_available);
    }
    let db = a.connect(false).unwrap();
    for sql in [
        "SELECT count(*) FROM text_spans WHERE text IN ('hidden','gone')",
        "SELECT count(*) FROM words WHERE text LIKE '%hidden%'",
    ] {
        assert_eq!(db.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap(), 0);
    }
    let markdown = std::fs::read_to_string(dir.path().join("markdown/1970-01-01.md")).unwrap();
    assert!(!markdown.contains("hidden") && markdown.contains("乙丙"));
    a.delete_window(1700, 1800).unwrap();
    assert_eq!(a.query(&query).unwrap()[1].text.as_deref(), Some("丙"));
}

#[test]
fn invalid_alignment_rolls_back_text_index_and_lease() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = record(&a, Track::Mic);
    let lease = a.claim(3000, 60000).unwrap().unwrap();
    for spans in [
        vec![],
        vec![span(-1, 5, "ab")],
        vec![span(0, 1002, "ab")],
        vec![span(0, 10, "a"), span(9, 20, "b")],
        vec![span(0, 1, "a")],
        vec![span(0, 10, "ba")],
    ] {
        assert!(a.commit_timed(&lease, 3001, "ab", None, &spans).is_err());
        assert!(a.reclaim(&id).is_err());
    }
    a.commit_timed(&lease, 3002, "ab", None, &[span(0, 1001, "ab")])
        .unwrap();
    a.reclaim(&id).unwrap();
}

#[test]
fn untimed_boundaries_across_batches_do_not_block_the_other_track() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    record(&a, Track::System);
    a.update(|db| {
        for i in 0..33 {
            let id = format!("{i:032x}");
            db.execute(
                "INSERT INTO segments(id,session,track,start_ms,offset_minutes,day,audio)
                        VALUES(?,'test','mic',1000,0,'1970-01-01',0)",
                [&id],
            )?;
            db.execute(
                "UPDATE segments SET end_ms=2000,text='untimed' WHERE id=?",
                [&id],
            )?;
            db.execute(
                "UPDATE jobs SET state='committed',verified_ms=3000 WHERE segment_id=?",
                [&id],
            )?;
        }
        Ok(())
    })
    .unwrap();
    assert!(matches!(
        a.delete_window_report(1500, 2500),
        Err(ArchiveError::TextExpansionRequired {
            indivisible_segments: 33,
            crossing_spans: 0
        })
    ));
    assert_eq!(a.query(&Query::default()).unwrap().len(), 34);
    let report = a.delete_window_allow_text_expansion(1500, 2500).unwrap();
    assert_eq!(report.indivisible_segments, 33);
    assert_eq!(report.affected_segments, 34);
    let entries = a.query(&Query::default()).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].track, Track::System);
    assert_eq!(entries[0].end_ms, 1500);
}
