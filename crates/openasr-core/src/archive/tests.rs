use super::*;
use std::fs;

fn pending(a: &Archive, track: Track, start: i64) -> String {
    let mut f = a.begin_audio("session", track, start, 60).unwrap();
    let id = f.id.clone();
    codec::encode_clip(&mut f, &[100; 16000]).unwrap();
    f.finish(start + 1000).unwrap();
    id
}

#[test]
fn simultaneous_tracks_restart_retry_search_and_reclaim() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let b = Archive::open(dir.path()).unwrap();
    let reader = Archive::open_read_only(dir.path()).unwrap();
    let (mic, system) = std::thread::scope(|s| {
        let mic = s.spawn(|| pending(&a, Track::Mic, 86_399_000));
        let system = pending(&b, Track::System, 86_399_000);
        (mic.join().unwrap(), system)
    });
    assert_eq!(a.pending(2).unwrap().len(), 2);
    assert!(a.reclaim(&mic).is_err());
    assert!(a.complete(&mic, &"x".repeat(65537), None).is_err());
    let reopened = Archive::open(dir.path()).unwrap();
    assert_eq!(reopened.pending(10).unwrap().len(), 2);
    reopened
        .complete(&mic, "Hello 离线语音", Some("A"))
        .unwrap();
    assert!(b.complete(&mic, "overwrite", None).is_err());
    assert_eq!(b.pending(10).unwrap()[0].id, system);
    let day = dir.path().join("markdown/1970-01-02.md");
    assert!(fs::read_to_string(&day).unwrap().contains("Hello 离线语音"));
    for keyword in ["HELLO", "线语"] {
        let q = Query {
            keyword: Some(keyword.into()),
            speaker: Some("A".into()),
            track: Some(Track::Mic),
            session: Some("session".into()),
            ..Query::default()
        };
        assert_eq!(reader.query(&q).unwrap()[0].id, mic);
    }
    let path = a.audio_path(&mic).unwrap();
    assert!(path.is_file());
    assert!(reader.reclaim(&mic).is_err());
    b.reclaim(&mic).unwrap();
    assert!(!path.exists());
    assert!(a.audio_path(&mic).is_err());
    assert!(
        fs::read_to_string(&day)
            .unwrap()
            .contains("audio_available=false")
    );
    fs::remove_file(&day).unwrap();
    a.rebuild_markdown().unwrap();
    assert!(fs::read_to_string(&day).unwrap().contains(&mic));
    assert_eq!(a.delete_window(86_400_000, 86_400_001).unwrap(), 0);
    b.delete_segment(&mic).unwrap();
    assert!(!day.exists());
    assert!(
        reader
            .query(&Query {
                keyword: Some("HELLO".into()),
                ..Query::default()
            })
            .unwrap()
            .is_empty()
    );
    assert_eq!(a.delete_window(86_399_000, 86_400_000).unwrap(), 1);
    assert!(reader.query(&Query::default()).unwrap().is_empty());
}

#[test]
fn active_recording_blocks_erasure_and_empty_intent_is_cleaned() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let mic = a.recording_guard().unwrap();
    let system = a.recording_guard().unwrap();
    assert!(a.deletion_guard().is_err());
    drop(mic);
    assert!(a.deletion_guard().is_err());
    drop(system);
    let erase = a.deletion_guard().unwrap();
    assert!(a.recording_guard().is_err());
    drop(erase);
    let empty = a.begin_audio("s", Track::System, 200, 0).unwrap();
    let path = a.part(&empty.id).unwrap();
    assert!(a.discard_unresolved_audio(&empty.id).is_err());
    assert!(a.delete_segment(&empty.id).is_err());
    assert!(path.exists());
    drop(empty);
    let c = Archive::open(dir.path()).unwrap();
    assert!(!path.exists());
    assert!(c.pending(1).unwrap().is_empty());
}

#[test]
fn replay_file_work_after_database_commit() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = pending(&a, Track::System, 0);
    let audio = a.audio_path(&id).unwrap();
    a.complete(&id, "private", None).unwrap();
    let day = dir.path().join("markdown/1970-01-01.md");
    let (_guard, db) = a.writer().unwrap();
    db.execute("INSERT INTO embeddings VALUES(?,'local',x'00')", [&id])
        .unwrap();
    db.execute("DELETE FROM segments WHERE id=?", [&id])
        .unwrap();
    assert_eq!(
        db.query_row("SELECT count(*) FROM embeddings", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    drop(db);
    drop(_guard);
    assert!(day.exists() && audio.exists());
    let reader = Archive::open_read_only(dir.path()).unwrap();
    assert!(reader.query(&Query::default()).unwrap().is_empty());
    assert!(day.exists() && audio.exists());
    Archive::open(dir.path()).unwrap();
    assert!(!day.exists() && !audio.exists());
}

#[test]
fn strict_inputs_and_no_implicit_read_only_creation() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("missing");
    assert!(Archive::open_read_only(&root).is_err());
    assert!(!root.exists());
    assert!(Archive::open(&root.join("../elsewhere")).is_err());
    let a = Archive::open(&root).unwrap();
    assert!(a.audio_path("../bad").is_err());
    assert!(a.begin_audio("a\nb", Track::Mic, 0, 0).is_err());
    assert!(a.begin_audio("s", Track::Mic, i64::MAX, 0).is_err());
    assert!(a.pending(0).is_err());
    assert!(a.delete_window(2, 2).is_err());
    assert!(serde_json::from_str::<Query>(r#"{"unknown":1}"#).is_err());
}

#[cfg(unix)]
#[test]
fn rejects_linked_database_audio_and_projection() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    let a = Archive::open(&root).unwrap();
    let target = dir.path().join("outside");
    fs::write(&target, "untouched").unwrap();
    let id = pending(&a, Track::Mic, 0);
    let audio = a.audio_path(&id).unwrap();
    fs::remove_file(&audio).unwrap();
    symlink(&target, audio).unwrap();
    assert!(a.audio_path(&id).is_err());
    symlink(&target, root.join("markdown/1970-01-01.md")).unwrap();
    a.complete(&id, "text", None).unwrap();
    assert!(a.markdown_pending().unwrap());
    let other = dir.path().join("other");
    fs::create_dir(&other).unwrap();
    fs::hard_link(&target, other.join("archive.sqlite3")).unwrap();
    assert!(Archive::open(&other).is_err());
    assert_eq!(fs::read_to_string(target).unwrap(), "untouched");
}

#[test]
fn concurrent_first_open_and_paged_pending_scope() {
    let dir = tempfile::tempdir().unwrap();
    let barrier = std::sync::Barrier::new(2);
    let record = |track, start| {
        barrier.wait();
        pending(&Archive::open(dir.path()).unwrap(), track, start)
    };
    let second = std::thread::scope(|scope| {
        let first = scope.spawn(|| record(Track::Mic, 0));
        let id = record(Track::System, 1000);
        first.join().unwrap();
        id
    });
    let archive = Archive::open_read_only(dir.path()).unwrap();
    let mut query = Query {
        offset: Some(1),
        limit: Some(1),
        ..Query::default()
    };
    assert_eq!(archive.query(&query).unwrap()[0].id, second);
    query.keyword = Some("unknown".into());
    query.speaker = Some("unknown".into());
    query.track = Some(Track::System);
    assert!(archive.has_pending(&query).unwrap());
    query.end_ms = Some(1000);
    assert!(!archive.has_pending(&query).unwrap());
}

#[test]
fn replay_both_sides_of_rename_and_salvage_last_decodable_page() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    for (i, renamed) in [true, false].into_iter().enumerate() {
        let mut f = a.begin_audio("s", Track::Mic, i as i64 * 2000, 0).unwrap();
        codec::encode_clip(&mut f, &[100; 16000]).unwrap();
        f.checkpoint().unwrap();
        let part = a.part(&f.id).unwrap();
        let sealed = a.audio(&f.id).unwrap();
        assert!(part.exists() && !sealed.exists());
        if !renamed {
            f.file.set_len(f.written - 1).unwrap();
        }
        drop(f);
        if renamed {
            fs::rename(&part, &sealed).unwrap();
        }
    }
    for _ in 0..2 {
        let reopened = Archive::open(dir.path()).unwrap();
        let records = reopened.pending(3).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].end_ms, 1000);
        assert!((2500..3000).contains(&records[1].end_ms));
        for e in records {
            assert!(!a.part(&e.id).unwrap().exists());
            let samples = decode_clip(&a.audio_path(&e.id).unwrap()).unwrap();
            assert_eq!(samples.len().div_ceil(16) as i64, e.end_ms - e.start_ms);
        }
    }
}

#[test]
fn staged_files_hidden_and_only_reaped_outside_active_split() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let guard = a.deletion_guard().unwrap();
    let mut f = a.begin_staged("s", Track::System, 0, 0).unwrap();
    codec::encode_clip(&mut f, &[500; 1600]).unwrap();
    let id = f.finish_staged(100).unwrap();
    let b = Archive::open(dir.path()).unwrap();
    assert!(b.audio_path(&id).is_err());
    assert!(b.query(&Query::default()).unwrap().is_empty());
    assert!(b.audio(&id).unwrap().exists());
    drop(guard);
    Archive::open(dir.path()).unwrap();
    assert!(!b.audio(&id).unwrap().exists());
}

#[test]
fn missing_and_orphan_audio_never_become_available_on_restart() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = pending(&a, Track::Mic, 0);
    let orphan = a.audio(&"a".repeat(32)).unwrap();
    fs::rename(a.audio_path(&id).unwrap(), &orphan).unwrap();
    for _ in 0..2 {
        let b = Archive::open(dir.path()).unwrap();
        assert!(orphan.exists());
        assert!(b.ensure_reconciled().is_err());
        assert!(b.delete_window(0, 1000).is_err());
        assert!(b.retry_failed(&id).is_err());
        assert!(!b.pending(2).unwrap()[0].audio_available);
        let db = b.connect(false).unwrap();
        assert_eq!(
            db.query_row("SELECT count(*) FROM anomalies", [], |r| r.get::<_, i64>(0))
                .unwrap(),
            2
        );
        assert_eq!(
            db.query_row("SELECT state FROM jobs WHERE segment_id=?", [&id], |r| {
                r.get::<_, String>(0)
            })
            .unwrap(),
            "failed"
        );
    }
}

#[test]
fn invalid_seal_and_timestamp_do_not_block_other_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let mut f = a.begin_audio("s", Track::System, MAX_MS - 1, 0).unwrap();
    codec::encode_clip(&mut f, &[0; 1600]).unwrap();
    assert!(f.finish(MAX_MS).is_err());
    let mut valid = a.begin_audio("s", Track::Mic, 0, 0).unwrap();
    codec::encode_clip(&mut valid, &[0; 1600]).unwrap();
    drop(valid);
    let b = Archive::open(dir.path()).unwrap();
    assert_eq!(b.pending(2).unwrap().len(), 1);
    assert!(b.ensure_reconciled().is_err());
}

#[test]
fn replay_projection_failure_after_commit() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = pending(&a, Track::Mic, 0);
    let day = dir.path().join("markdown/1970-01-01.md");
    fs::create_dir(&day).unwrap();
    a.complete(&id, "OpenASR 123 中英Mix", None).unwrap();
    assert!(a.markdown_pending().unwrap());
    let reopened = Archive::open(dir.path()).unwrap();
    assert!(reopened.rebuild_markdown().is_err());
    let other = pending(&reopened, Track::System, 86_400_000);
    reopened.complete(&other, "second day", None).unwrap();
    assert!(dir.path().join("markdown/1970-01-02.md").is_file());
    fs::remove_dir(&day).unwrap();
    let b = Archive::open(dir.path()).unwrap();
    assert!(!b.markdown_pending().unwrap());
    assert!(fs::read_to_string(day).unwrap().contains(&id));
    for term in ["openasr", "123", "中", "中英", "英Mix"] {
        let hits = b
            .query(&Query {
                keyword: Some(term.into()),
                ..Query::default()
            })
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].verified_ms.is_some());
    }
}

#[test]
fn torn_seal_never_publishes_or_discards_undecodable_original() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let mut f = a.begin_audio("s", Track::Mic, 0, 0).unwrap();
    codec::encode_clip(&mut f, &[0; 1600]).unwrap();
    let id = f.id.clone();
    f.file.set_len(f.written - 1).unwrap();
    assert!(f.finish(100).is_err());
    let b = Archive::open(dir.path()).unwrap();
    assert!(b.pending(2).unwrap().is_empty());
    assert!(b.part(&id).unwrap().is_file());
    assert!(!b.audio(&id).unwrap().exists());
    assert!(b.ensure_reconciled().is_err());
}

#[test]
fn text_without_verification_is_not_reclaimable() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = pending(&a, Track::Mic, 0);
    a.update(|tx| {
        tx.execute("UPDATE segments SET text='unverified' WHERE id=?", [&id])?;
        Ok(())
    })
    .unwrap();
    assert!(a.reclaim(&id).is_err());
    assert!(a.audio_path(&id).unwrap().is_file());
}

#[test]
fn context_is_session_scoped_and_search_pages_the_union() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let mut ids = Vec::new();
    for (i, text) in ["before", "会议", "MeetING 会议", "meeting", "after"]
        .iter()
        .enumerate()
    {
        let id = pending(&a, Track::Mic, i as i64 * 1000);
        a.complete(&id, text, None).unwrap();
        ids.push(id);
    }
    let mut other = a.begin_audio("other", Track::System, 1500, 0).unwrap();
    codec::encode_clip(&mut other, &[0; 1600]).unwrap();
    other.finish(1600).unwrap();
    let read = |q: &Query| {
        a.query(q)
            .unwrap()
            .into_iter()
            .map(|e| e.id)
            .collect::<Vec<_>>()
    };
    let mut q = Query {
        id: Some(ids[2].clone()),
        context: Some(1),
        ..Default::default()
    };
    assert_eq!(read(&q), ids[1..4]);
    q.end_ms = Some(2000);
    assert!(read(&q).is_empty());
    q = Query {
        keywords: vec!["议".into(), "meeting".into(), "议".into()],
        limit: Some(2),
        ..Default::default()
    };
    assert_eq!(read(&q), ids[1..3]);
    q.offset = Some(2);
    assert_eq!(read(&q), ids[3..4]);
    let files = fs::read_dir(dir.path().join("markdown"))
        .unwrap()
        .map(|f| f.unwrap().file_name())
        .collect::<Vec<_>>();
    assert_eq!(files, ["1970-01-01.md"]);
}

#[cfg(unix)]
#[test]
fn markdown_directory_cannot_redirect_projection() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    let a = Archive::open(&root).unwrap();
    let id = pending(&a, Track::Mic, 0);
    fs::remove_dir(root.join("markdown")).unwrap();
    std::os::unix::fs::symlink(dir.path(), root.join("markdown")).unwrap();
    a.complete(&id, "text", None).unwrap();
    assert!(a.markdown_pending().unwrap());
    assert!(Archive::open(&root).unwrap().markdown_pending().unwrap());
    assert!(!dir.path().join("1970-01-01.md").exists());
}

#[test]
fn exact_header_pages_are_empty_but_corruption_requires_explicit_discard() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    for size in [47, 98, 99] {
        let mut f = a.begin_audio("s", Track::Mic, 0, 0).unwrap();
        codec::encode_clip(&mut f, &[0; 1600]).unwrap();
        let id = f.id.clone();
        let part = a.part(&id).unwrap();
        f.file.set_len(size).unwrap();
        drop(f);
        if size == 99 {
            assert!(a.delete_window(0, 1000).is_err());
            assert!(part.exists());
            a.discard_unresolved_audio(&id).unwrap();
        }
        assert_eq!(a.delete_window(0, 1000).unwrap(), 0);
        assert!(!part.exists());
    }
    let mut f = a.begin_audio("s", Track::Mic, 0, 0).unwrap();
    codec::encode_clip(&mut f, &[0; 1600]).unwrap();
    let id = f.id.clone();
    drop(f);
    let part = a.part(&id).unwrap();
    let mut bytes = fs::read(&part).unwrap();
    bytes.truncate(98);
    bytes[22] ^= 1;
    fs::write(&part, &bytes).unwrap();
    assert!(a.delete_window(0, 1000).is_err());
    assert_eq!(fs::read(&part).unwrap(), bytes);
    a.discard_unresolved_audio(&id).unwrap();
    assert!(!part.exists());
}

#[test]
fn discard_unresolved_audio_preserves_published_audio_and_unselected_orphans() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = pending(&a, Track::Mic, 0);
    assert!(a.discard_unresolved_audio(&id).is_err());
    let orphan = "a".repeat(32);
    let path = a.audio(&orphan).unwrap();
    fs::write(&path, b"unknown").unwrap();
    fs::write(a.part(&id).unwrap(), b"stray").unwrap();
    a.discard_unresolved_audio(&id).unwrap();
    assert!(a.audio_path(&id).unwrap().exists());
    assert!(path.exists());
    assert!(a.ensure_reconciled().is_err());
    a.discard_unresolved_audio(&orphan).unwrap();
    assert!(!path.exists());
    a.ensure_reconciled().unwrap();
}

#[test]
fn erasure_reports_stale_projection_and_rebuild_retries_after_database_delete() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = pending(&a, Track::Mic, 0);
    a.complete(&id, "private", None).unwrap();
    let day = dir.path().join("markdown/1970-01-01.md");
    let stage = dir.path().join(".day.tmp");
    fs::create_dir(&stage).unwrap();
    assert!(a.delete_window(0, 1000).is_err());
    assert!(a.query(&Query::default()).unwrap().is_empty());
    assert!(!a.audio(&id).unwrap().exists());
    assert!(day.exists());
    let b = Archive::open(dir.path()).unwrap();
    assert!(b.markdown_pending().unwrap());
    assert!(b.delete_window(0, 1000).is_err());
    fs::remove_dir(stage).unwrap();
    b.rebuild_markdown().unwrap();
    assert!(!day.exists());
    assert!(!b.markdown_pending().unwrap());
}

#[test]
fn recovery_continues_past_deleted_metadata_batch() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    a.update(|db| {
        db.execute_batch(
            "WITH RECURSIVE ids(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM ids WHERE n<129)
            INSERT INTO segments(id,session,track,start_ms,offset_minutes,day)
            SELECT printf('%032x',n),'s','mic',0,0,'1970-01-01' FROM ids",
        )?;
        Ok(())
    })
    .unwrap();
    Archive::open(dir.path())
        .unwrap()
        .ensure_reconciled()
        .unwrap();
}

#[test]
fn unpublished_v1_databases_are_rejected_without_migration() {
    let dir = tempfile::tempdir().unwrap();
    let archive = Archive::open(dir.path()).unwrap();
    archive
        .connect(true)
        .unwrap()
        .execute_batch("PRAGMA user_version=1;")
        .unwrap();
    assert!(Archive::open_read_only(dir.path()).is_err());
    assert!(Archive::open(dir.path()).is_err());
}
