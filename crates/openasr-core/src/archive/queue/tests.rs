use super::*;
use crate::archive::codec::encode_clip;

fn publish(a: &Archive, start: i64) -> String {
    let mut file = a.begin_audio("session", Track::Mic, start, 0).unwrap();
    let id = file.id.clone();
    encode_clip(&mut file, &[100; 16000]).unwrap();
    file.finish(start + 1000).unwrap();
    id
}

#[test]
fn checkpoint_renews_and_restart_fences_expired_lease() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = publish(&a, 0);
    assert!(a.claim(MAX_MS, i64::MAX).is_err());
    let old = a.claim(1000, 100).unwrap().unwrap();
    assert!(a.complete(&id, "bypass", None).is_err());
    a.checkpoint(&old, 1050, 500).unwrap();
    assert!(a.checkpoint(&old, 1060, 499).is_err());
    assert!(a.checkpoint(&old, 1060, 1001).is_err());
    let b = Archive::open(dir.path()).unwrap();
    assert!(b.claim(1100, 100).unwrap().is_none());
    assert!(a.commit(&old, 1150, "late", None).is_err());
    assert!(b.claim(1150, 100).unwrap().is_none());
    assert_eq!(b.backlog().unwrap().retry, 1);
    let next = b.claim(2150, 100).unwrap().unwrap();
    assert_eq!((next.progress_ms, next.attempt), (500, 2));
    assert!(a.fail(&old, 2150, "late").is_err());
    assert!(a.commit(&old, 2150, "late", None).is_err());
    assert!(b.commit(&next, 2150, "  ", None).is_err());
    b.commit(&next, 2160, "verified", Some("A")).unwrap();
    assert!(b.commit(&next, 2160, "duplicate", None).is_err());
    assert_eq!(a.backlog().unwrap().last_success_ms, Some(2160));
    assert_eq!(
        a.query(&Default::default()).unwrap()[0].verified_ms,
        Some(2160)
    );
    a.reclaim(&id).unwrap();
}

#[test]
fn backoff_skips_poison_job_and_manual_retry_resets_budget() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = publish(&a, 0);
    let other = publish(&a, 1000);
    let stats = Archive::open_read_only(dir.path())
        .unwrap()
        .backlog()
        .unwrap();
    assert_eq!(
        (stats.pending, stats.total_duration_ms, stats.oldest_ms),
        (2, 2000, Some(0))
    );
    let first = a.claim(2000, 100).unwrap().unwrap();
    a.fail(&first, 2000, "private").unwrap();
    let second = a.claim(2001, 100).unwrap().unwrap();
    assert_eq!(second.entry.id, other);
    a.delete_segment(&other).unwrap();
    assert!(a.commit(&second, 2002, "deleted", None).is_err());
    assert!(a.retry_failed(&other).is_err());
    for now in [3000, 5000] {
        assert!(a.claim(now - 1, 100).unwrap().is_none());
        let lease = a.claim(now, 100).unwrap().unwrap();
        a.fail(&lease, now, "private").unwrap();
    }
    assert!(a.claim(9000, 100).unwrap().is_none());
    let stats = a.backlog().unwrap();
    assert_eq!((stats.failed, stats.deleted), (1, 1));
    a.retry_failed(&id).unwrap();
    assert_eq!(a.claim(9001, 100).unwrap().unwrap().attempt, 1);
}

#[test]
fn missing_index_rolls_back_completion() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let id = publish(&a, 0);
    a.update(|db| {
        db.execute_batch("DROP TRIGGER completed")?;
        Ok(())
    })
    .unwrap();
    assert!(a.complete(&id, "not indexed", None).is_err());
    assert!(a.reclaim(&id).is_err());
    assert_eq!(a.backlog().unwrap().pending, 1);
    assert_eq!(a.pending(1).unwrap()[0].id, id);
}

#[test]
fn release_preserves_checkpoint_and_retry_budget_and_fences_old_workers() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    publish(&a, 0);
    let first = a.claim(0, 100).unwrap().unwrap();
    a.fail(&first, 0, "worker").unwrap();
    let old = a.claim(1000, 100).unwrap().unwrap();
    a.checkpoint(&old, 1050, 500).unwrap();
    assert!(a.release(&old, 1049).is_err());
    assert_eq!(a.lease_samples(&old, 1100).unwrap().len(), 16000);
    a.release(&old, 1100).unwrap();
    assert_eq!(a.backlog().unwrap().pending, 1);
    let new = a.claim(1100, 100).unwrap().unwrap();
    assert_eq!((new.attempt, new.progress_ms), (2, 500));
    assert!(a.lease_samples(&old, 1101).is_err());
    assert!(a.lease_samples(&new, 1200).is_err());
    assert!(a.release(&old, 1101).is_err());
    assert!(a.commit(&old, 1101, "stale", None).is_err());
    assert!(a.release(&new, 1200).is_err());
    assert_eq!(a.backlog().unwrap().running, 1);
}

#[test]
fn failed_ids_page_only_terminal_jobs_in_publication_order() {
    let dir = tempfile::tempdir().unwrap();
    let a = Archive::open(dir.path()).unwrap();
    let reader = Archive::open_read_only(dir.path()).unwrap();
    let first = publish(&a, 1000);
    let second = publish(&a, 0);
    for now in [0, 1000, 3000] {
        assert!(reader.failed_ids(0, 100).unwrap().is_empty());
        for _ in 0..2 {
            let lease = a.claim(now, 100).unwrap().unwrap();
            a.fail(&lease, now, "private").unwrap();
        }
    }
    assert!(reader.failed_ids(0, 0).is_err());
    assert!(reader.failed_ids(0, 101).is_err());
    assert_eq!(
        reader.failed_ids(0, 1).unwrap(),
        std::slice::from_ref(&first)
    );
    assert_eq!(
        reader.failed_ids(1, 1).unwrap(),
        std::slice::from_ref(&second)
    );
    assert!(reader.failed_ids(2, 1).unwrap().is_empty());
    a.retry_failed(&first).unwrap();
    a.delete_segment(&second).unwrap();
    assert!(reader.failed_ids(0, 100).unwrap().is_empty());
}
