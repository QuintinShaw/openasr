use super::*;

#[test]
fn query_validate_matches_query_on_empty_archive() -> StoreResult<()> {
    let default = Query::default();
    default.validate()?;
    let dir = tempfile::tempdir()?;
    let archive = Archive::open(dir.path())?;
    assert!(archive.query(&default)?.is_empty());
    for (query, error) in [
        (
            Query {
                limit: Some(0),
                ..default.clone()
            },
            "limit",
        ),
        (
            Query {
                start_ms: Some(-1),
                ..default.clone()
            },
            "time range",
        ),
        (
            Query {
                id: Some("bad".into()),
                ..default.clone()
            },
            "segment id",
        ),
        (
            Query {
                speaker: Some("\n".into()),
                ..default.clone()
            },
            "metadata",
        ),
        (
            Query {
                context: Some(0),
                ..default.clone()
            },
            "context",
        ),
        (
            Query {
                keywords: vec!["word".into(); 33],
                ..default.clone()
            },
            "keyword count",
        ),
        (
            Query {
                keyword: Some(String::new()),
                ..default
            },
            "metadata",
        ),
    ] {
        assert!(matches!(query.validate(), Err(Invalid(reason)) if reason == error));
        assert!(matches!(archive.query(&query), Err(Invalid(reason)) if reason == error));
    }
    Ok(())
}

#[test]
fn exact_id_preserves_filters_visibility_and_pagination() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let archive = Archive::open(dir.path())?;
    archive.connect(true)?.execute_batch(
        "INSERT INTO segments(id,session,track,start_ms,end_ms,offset_minutes,day,staged,audio)
         VALUES (printf('%032x',1),'demo','mic',100,200,0,'1970-01-01',0,0),
                (printf('%032x',2),'demo','mic',200,300,0,'1970-01-01',0,0),
                (printf('%032x',3),'demo','mic',300,400,0,'1970-01-01',0,0),
                (printf('%032x',4),'demo','mic',400,500,0,'1970-01-01',1,0),
                (printf('%032x',5),'demo','mic',500,NULL,0,'1970-01-01',0,0);
         UPDATE segments SET text='OpenASR 会议',speaker='A' WHERE start_ms IN (100,200);",
    )?;
    let reader = Archive::open_read_only(dir.path())?;
    let id = |n| format!("{n:032x}");
    for context in [None, Some(0)] {
        let mut query = Query {
            id: Some(id(1)),
            context,
            start_ms: Some(150),
            end_ms: Some(250),
            session: Some("demo".into()),
            track: Some(Track::Mic),
            speaker: Some("A".into()),
            limit: Some(2),
            ..Query::default()
        };
        for (keyword, short) in [
            (None, false),
            (Some("openASR"), false),
            (None, true),
            (Some("absent"), true),
        ] {
            query.keyword = keyword.map(str::to_owned);
            query.keywords = if short {
                vec!["会议".into()]
            } else {
                Vec::new()
            };
            let hits = reader.query(&query)?;
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].id, id(1));
        }
        for miss in [
            Query {
                start_ms: Some(200),
                ..query.clone()
            },
            Query {
                session: Some("other".into()),
                ..query.clone()
            },
            Query {
                track: Some(Track::System),
                ..query.clone()
            },
            Query {
                speaker: Some("B".into()),
                ..query.clone()
            },
            Query {
                keywords: Vec::new(),
                ..query.clone()
            },
            Query {
                offset: Some(1),
                ..query
            },
        ] {
            assert!(reader.query(&miss)?.is_empty(), "{miss:?}");
        }
        for hidden in [4, 5, 6] {
            let query = Query {
                id: Some(id(hidden)),
                context,
                ..Query::default()
            };
            assert!(reader.query(&query)?.is_empty());
            assert!(!reader.has_pending(&query)?);
        }
        let pending = Query {
            id: Some(id(3)),
            context,
            keyword: Some("absent".into()),
            offset: Some(1),
            ..Query::default()
        };
        assert!(reader.query(&pending)?.is_empty());
        assert!(reader.has_pending(&pending)?);
        assert!(!reader.has_pending(&Query {
            id: Some(id(1)),
            ..pending
        })?);
    }
    Ok(())
}

#[test]
fn exact_id_query_plan_seeks_integer_primary_key() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let archive = Archive::open(dir.path())?;
    let db = archive.connect(false)?;
    let id = "00000000000000000000000000000001";
    for context in [None, Some(0)] {
        let query = Query {
            id: Some(id.into()),
            context,
            ..Query::default()
        };
        for (has_phrases, has_short) in [(false, false), (true, false), (false, true), (true, true)]
        {
            let sql = query.select_sql(has_phrases, has_short);
            let mut stmt = db.prepare(&format!("EXPLAIN QUERY PLAN {sql}"))?;
            // EXPLAIN reports the access path without evaluating the bind values.
            let plan = stmt
                .raw_query()
                .mapped(|row| row.get::<_, String>(3))
                .collect::<Result<Vec<_>, _>>()?;
            assert!(
                plan.iter()
                    .any(|step| step.starts_with("SEARCH segments USING INTEGER PRIMARY KEY")),
                "{plan:?}"
            );
            assert!(
                plan.iter().any(
                    |step| step.starts_with("SEARCH segments USING COVERING INDEX")
                        && step.ends_with("(id=?)")
                ),
                "{plan:?}"
            );
            assert!(
                !plan.iter().any(|step| step.starts_with("SCAN segments")),
                "{plan:?}"
            );
        }
    }
    Ok(())
}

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
