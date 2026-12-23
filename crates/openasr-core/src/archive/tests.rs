use super::*;
use std::fs;

fn pending(a: &Archive, track: Track, start: i64) -> String {
    let mut f = a.begin_audio("session", track, start, 60).unwrap();
    let id = f.id.clone();
    f.write_all(b"test audio").unwrap();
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
    let day = dir.path().join("1970-01-02.md");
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
    assert!(day.exists());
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
    assert_eq!(a.delete_window(86_399_999, 86_400_000).unwrap(), 1);
    assert!(reader.query(&Query::default()).unwrap().is_empty());
}

#[test]
fn active_deletion_cannot_be_undone_by_late_finish_or_completion() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let mut f = a.begin_audio("s", Track::Mic, 100, 0).unwrap();
    let id = f.id.clone();
    f.write_all(b"active").unwrap();
    let b = Archive::open(dir.path()).unwrap();
    assert!(b.pending(1).unwrap().is_empty());
    assert_eq!(b.delete_window(0, 100).unwrap(), 0);
    assert_eq!(b.delete_window(101, 200).unwrap(), 1);
    assert!(f.finish(200).is_err());
    assert!(a.complete(&id, "late", None).is_err());
    assert!(!a.audio(&id).unwrap().exists());
    let empty = a.begin_audio("s", Track::System, 200, 0).unwrap();
    let path = a.audio(&empty.id).unwrap();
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
    let day = dir.path().join("1970-01-01.md");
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
    symlink(&target, root.join("1970-01-01.md")).unwrap();
    assert!(a.complete(&id, "text", None).is_err());
    let other = dir.path().join("other");
    fs::create_dir(&other).unwrap();
    fs::hard_link(&target, other.join("archive.sqlite3")).unwrap();
    assert!(Archive::open(&other).is_err());
    assert_eq!(fs::read_to_string(target).unwrap(), "untouched");
}
