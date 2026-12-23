use super::*;

#[test]
fn trigram_and_short_literals_share_one_cross_day_page() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let archive = Archive::open(dir.path())?;
    let midnight = 86_400_000;
    for (i, text) in [
        "OpenASR",
        "议A",
        "项目OpenASR2026说\"好\"",
        "会议",
        "OpenASR",
    ]
    .iter()
    .enumerate()
    {
        let start = midnight - 2000 + i as i64 * 1000;
        let mut f = archive.begin_audio("session", Track::Mic, start, 0)?;
        let id = f.id.clone();
        codec::encode_clip(&mut f, &[100; 16000])?;
        f.finish(start + 1000)?;
        archive.complete(&id, text, None)?;
    }
    let reader = Archive::open_read_only(dir.path())?;
    let mut q = Query {
        start_ms: Some(midnight - 1000),
        end_ms: Some(midnight + 2000),
        ..Default::default()
    };
    for term in ["openASR", "目op", "202", "26", "\"好\"", "项"] {
        q.keyword = Some(term.into());
        let hits = reader.query(&q)?;
        assert_eq!(hits.len(), 1, "{term}");
        assert_eq!(hits[0].start_ms, midnight);
    }
    q.keyword = Some("议a".into());
    q.keywords = vec!["OPENASR".into(), "26".into(), "会议".into()];
    q.limit = Some(1);
    for offset in 0..3 {
        q.offset = Some(offset);
        let hits = reader.query(&q)?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].start_ms, midnight - 1000 + i64::from(offset) * 1000);
    }
    q.offset = Some(3);
    assert!(reader.query(&q)?.is_empty());
    Ok(())
}

#[test]
fn gaps_page_bounds_and_ties() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let archive = Archive::open(dir.path())?;
    archive.update(|db| {
        db.execute(
            "WITH RECURSIVE n(i) AS (VALUES(0) UNION ALL SELECT i+1 FROM n WHERE i<1000)
             INSERT INTO gaps SELECT printf('s%d',i),'mic',1,3,'pause' FROM n",
            [],
        )?;
        Ok(())
    })?;
    let first = archive.gaps(2, 3)?;
    assert_eq!(first.len(), 1000);
    let last = archive.gaps_page(2, 3, 2, 999)?;
    assert_eq!(last.len(), 2);
    assert_eq!(last[0], first[999]);
    assert_eq!(last[1].session, "s1000");
    assert!(archive.gaps_page(3, 4, 1, 0)?.is_empty());
    assert!(archive.gaps_page(1, 2, 0, 0).is_err());
    assert!(archive.gaps_page(1, 2, 1001, 0).is_err());
    Ok(())
}
