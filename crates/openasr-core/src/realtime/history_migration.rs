//! Upgrade the daemon history before opening it for business operations.

use std::{fs, io, path::Path};

use rusqlite::{OpenFlags, Transaction};

use super::*;

pub(crate) fn prepare_history(
    home: &Path,
    warnings: &mut Vec<String>,
) -> Result<(), DaemonHistoryStoreError> {
    let store = DaemonHistoryStore::open(home);
    fs::create_dir_all(&store.root).map_err(|source| DaemonHistoryStoreError::CreateDir {
        path: store.root.clone(),
        source,
    })?;
    let mut conn = open_history_database(
        &store.db_path(),
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
    )?;
    match history_version(&conn)? {
        HISTORY_SCHEMA_VERSION => return Ok(()),
        0 => {}
        found => return Err(DaemonHistoryStoreError::UnsupportedVersion { found }),
    }
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(DaemonHistoryStoreError::Query)?;
    match history_version(&tx)? {
        0 => {}
        HISTORY_SCHEMA_VERSION => return Ok(()),
        found => return Err(DaemonHistoryStoreError::UnsupportedVersion { found }),
    }
    upgrade_sqlite(&tx, warnings).map_err(DaemonHistoryStoreError::Query)?;
    import_index(&tx, &store.root, warnings)?;
    tx.pragma_update(None, "user_version", HISTORY_SCHEMA_VERSION)
        .map_err(DaemonHistoryStoreError::Query)?;
    tx.commit().map_err(DaemonHistoryStoreError::Query)?;
    // Older stores are already in WAL mode. For a fresh database, SQLite
    // allows this transition only after the schema transaction commits.
    if let Err(error) = conn.pragma_update(None, "journal_mode", "WAL") {
        warnings.push(format!(
            "History was prepared, but WAL could not be enabled: {error}"
        ));
    }
    Ok(())
}

fn upgrade_sqlite(tx: &Transaction<'_>, warnings: &mut Vec<String>) -> rusqlite::Result<()> {
    ensure_schema(tx)?;
    for (column, definition) in [
        ("segments_json", "TEXT"),
        ("revision", "INTEGER NOT NULL DEFAULT 0"),
    ] {
        if !tx
            .prepare("SELECT 1 FROM pragma_table_info('history_entries') WHERE name = ?1")?
            .exists([column])?
        {
            tx.execute(
                &format!("ALTER TABLE history_entries ADD COLUMN {column} {definition}"),
                [],
            )?;
        }
    }
    // Keyset batches bound memory without updating a table while a cursor
    // over that same table is live. Only the old bare arrays are rewritten.
    let mut last = None::<String>;
    loop {
        let batch = tx.prepare("SELECT id, segments_json FROM history_entries WHERE segments_json IS NOT NULL AND (?1 IS NULL OR id > ?1) ORDER BY id LIMIT 128")?
            .query_map([last.as_deref()], |r| Ok((r.get::<_, String>(0)?, r.get_ref(1)?.as_str().ok().map(str::to_owned))))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        if batch.is_empty() {
            break;
        }
        for (id, json) in &batch {
            if let Some(json) = json.as_deref()
                && json.trim_start().starts_with('[')
            {
                if serde_json::from_str::<Vec<Segment>>(json).is_ok() {
                    // Wrap the validated original rather than reserializing it:
                    // retired fields such as speaker_profile_id are still data.
                    let body = format!("{{\"segments\":{json}}}");
                    tx.execute(
                        "UPDATE history_entries SET segments_json = ?1 WHERE id = ?2",
                        params![body, id],
                    )?;
                    continue;
                }
            } else if json
                .as_deref()
                .is_some_and(|json| serde_json::from_str::<PersistedTranscriptBody>(json).is_ok())
            {
                continue;
            }
            warnings.push(format!(
                "History entry {id:?} has malformed timestamps; its original data was kept."
            ));
        }
        last = batch.into_iter().last().map(|(id, _)| id);
    }
    Ok(())
}

#[derive(Deserialize)]
struct LegacyIndex {
    version: u64,
    entries: Vec<serde_json::Value>,
}

fn import_index(
    tx: &Transaction<'_>,
    root: &Path,
    warnings: &mut Vec<String>,
) -> Result<(), DaemonHistoryStoreError> {
    let path = root.join("index.json");
    let index = match read_regular_text(&path) {
        Ok(text) => serde_json::from_str::<LegacyIndex>(&text).map_err(|e| e.to_string()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => Err(e.to_string()),
    }
    .and_then(|index| {
        if index.version == 1 {
            Ok(index)
        } else {
            Err(format!("unsupported index version {}", index.version))
        }
    });
    let index = match index {
        Ok(index) => index,
        Err(reason) => {
            warnings.push(format!(
                "Legacy history index at {path:?} was skipped and left untouched: {reason}"
            ));
            return Ok(());
        }
    };
    let texts = root.join("texts");
    let safe_texts = fs::symlink_metadata(&texts).is_ok_and(|m| m.is_dir());
    for (position, mut value) in index.entries.into_iter().enumerate() {
        let Some(fields) = value.as_object_mut() else {
            warnings.push(format!(
                "Legacy history row {position} is malformed; its original data was kept."
            ));
            continue;
        };
        fields.insert("revision".into(), 0.into());
        if fields.get("provenance").and_then(|v| v.as_str()) == Some("auto_saved") {
            fields.insert("provenance".into(), "recorded".into());
        }
        let Ok(entry) = serde_json::from_value::<DaemonHistoryEntry>(value) else {
            warnings.push(format!(
                "Legacy history row {position} is malformed; its original data was kept."
            ));
            continue;
        };
        if !safe_texts
            || validate_history_id(&entry.id).is_err()
            || entry.created_at_unix_seconds > i64::MAX as u64
        {
            warnings.push(format!("Legacy history entry {:?} has an invalid ID, timestamp or text directory; its original data was kept.", entry.id));
            continue;
        }
        let text = match read_regular_text(&texts.join(format!("{}.txt", entry.id))) {
            Ok(text) => text,
            Err(e) => {
                warnings.push(format!("Legacy history entry {:?} could not be read ({e}); its original data was kept.", entry.id));
                continue;
            }
        };
        let inserted = tx.execute("INSERT INTO history_entries (id,kind,model,created_at_unix_seconds,source_name,duration_seconds,output_format,diarization_active,provenance,formats,preview,text) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,'[\"text\"]',?10,?11) ON CONFLICT(id) DO NOTHING",
            params![entry.id,entry.kind.as_str(),entry.model,entry.created_at_unix_seconds as i64,entry.source_name,entry.duration_seconds,entry.output_format.map(ResponseFormat::as_str),entry.diarization_active,entry.provenance.map(DaemonHistoryProvenance::as_str),entry.preview,text]).map_err(DaemonHistoryStoreError::Query)?;
        if inserted == 0 {
            warnings.push(format!("Legacy history entry {:?} conflicts with an existing ID; neither record was overwritten.", entry.id));
            continue;
        }
        let search = format!(
            "{} {} {text}",
            entry.model,
            entry.source_name.as_deref().unwrap_or("")
        );
        tx.execute(
            "INSERT INTO history_entries_fts (id, search_text) VALUES (?1, ?2)",
            params![entry.id, search],
        )
        .map_err(DaemonHistoryStoreError::Query)?;
    }
    Ok(())
}

fn read_regular_text(path: &Path) -> io::Result<String> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular file",
        ));
    }
    fs::read_to_string(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: &str = include_str!("../../tests/fixtures/user-data/history-v0.1.6/index.json");
    const BODY: &str =
        include_str!("../../tests/fixtures/user-data/history-v0.1.6/texts/hist-1798691949871.txt");
    const OLD_NO_SEGMENTS: &str =
        include_str!("../../tests/fixtures/user-data/history-v0.1.10.sql");

    fn seed_index(store: &DaemonHistoryStore) -> String {
        let id = serde_json::from_str::<LegacyIndex>(INDEX).unwrap().entries[0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        fs::create_dir_all(store.root.join("texts")).unwrap();
        fs::write(store.root.join("index.json"), INDEX).unwrap();
        fs::write(store.root.join("texts").join(format!("{id}.txt")), BODY).unwrap();
        id
    }

    #[test]
    fn daemon_history_store_upgrades_each_published_shape() {
        for (sql, segments) in [
            (OLD_NO_SEGMENTS, 0),
            (
                include_str!("../../tests/fixtures/user-data/history-v0.1.23.sql"),
                1,
            ),
            (
                include_str!("../../tests/fixtures/user-data/history-v0.1.30.sql"),
                1,
            ),
            (
                include_str!("../../tests/fixtures/user-data/history-v0.1.41.sql"),
                1,
            ),
        ] {
            let home = tempfile::tempdir().unwrap();
            let store = DaemonHistoryStore::open(home.path());
            let id = seed_index(&store);
            Connection::open(store.db_path())
                .unwrap()
                .execute_batch(sql)
                .unwrap();
            let mut warnings = Vec::new();
            prepare_history(home.path(), &mut warnings).unwrap();
            assert!(warnings.is_empty());
            assert_eq!(
                store.get("hist-sql").unwrap().unwrap().segments.len(),
                segments
            );
            let imported = store.get(&id).unwrap().unwrap();
            assert_eq!(imported.text, BODY);
            assert_eq!(
                imported.entry.provenance,
                Some(DaemonHistoryProvenance::Recorded)
            );
            let matches = store
                .query(&DaemonHistoryQuery {
                    search: Some("migration example".into()),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(matches.entries.len(), 1);
            let before = fs::read(store.db_path()).unwrap();
            prepare_history(home.path(), &mut warnings).unwrap();
            assert_eq!(before, fs::read(store.db_path()).unwrap());
            assert!(warnings.is_empty());
            assert_eq!(
                fs::read_to_string(store.root.join("index.json")).unwrap(),
                INDEX
            );
        }
    }

    #[test]
    fn daemon_history_store_rolls_back_and_reports_conflicts() {
        let home = tempfile::tempdir().unwrap();
        let store = DaemonHistoryStore::open(home.path());
        let id = seed_index(&store);
        let conn = Connection::open(store.db_path()).unwrap();
        conn.execute_batch(OLD_NO_SEGMENTS).unwrap();
        conn.execute_batch("CREATE TRIGGER interrupt_import BEFORE INSERT ON history_entries BEGIN SELECT RAISE(ABORT, 'interrupted import'); END;").unwrap();
        let before = fs::read(store.db_path()).unwrap();
        assert!(prepare_history(home.path(), &mut Vec::new()).is_err());
        assert_eq!(fs::read(store.db_path()).unwrap(), before);
        assert_eq!(
            fs::read_to_string(store.root.join("index.json")).unwrap(),
            INDEX
        );
        conn.execute_batch("DROP TRIGGER interrupt_import").unwrap();
        conn.execute("UPDATE history_entries SET id = ?1", [&id])
            .unwrap();
        drop(conn);
        let mut warnings = Vec::new();
        prepare_history(home.path(), &mut warnings).unwrap();
        assert!(warnings[0].contains("conflicts"));
        assert_eq!(
            store.get(&id).unwrap().unwrap().text,
            "Synthetic SQLite migration"
        );
    }

    #[test]
    fn unusable_legacy_index_does_not_prevent_sqlite_upgrade() {
        for input in [
            Some("{broken"),
            Some(r#"{"version":99,"entries":[]}"#),
            None,
        ] {
            let home = tempfile::tempdir().unwrap();
            let store = DaemonHistoryStore::open(home.path());
            fs::create_dir_all(&store.root).unwrap();
            let index = store.root.join("index.json");
            if let Some(input) = input {
                fs::write(&index, input).unwrap();
            } else {
                fs::create_dir(&index).unwrap();
            }
            Connection::open(store.db_path())
                .unwrap()
                .execute_batch(OLD_NO_SEGMENTS)
                .unwrap();
            let mut warnings = Vec::new();
            prepare_history(home.path(), &mut warnings).unwrap();
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains("skipped and left untouched"));
            assert_eq!(
                store.get("hist-sql").unwrap().unwrap().text,
                "Synthetic SQLite migration"
            );
            if let Some(input) = input {
                assert_eq!(fs::read_to_string(index).unwrap(), input);
            } else {
                assert!(index.is_dir());
            }
            warnings.clear();
            prepare_history(home.path(), &mut warnings).unwrap();
            assert!(warnings.is_empty());
        }
    }

    #[test]
    fn daemon_history_store_reports_malformed_body_without_overwriting_it() {
        let home = tempfile::tempdir().unwrap();
        let store = DaemonHistoryStore::open(home.path());
        fs::create_dir_all(&store.root).unwrap();
        let conn = Connection::open(store.db_path()).unwrap();
        conn.execute_batch(include_str!(
            "../../tests/fixtures/user-data/history-v0.1.23.sql"
        ))
        .unwrap();
        conn.execute("UPDATE history_entries SET segments_json = '[broken'", [])
            .unwrap();
        drop(conn);
        let mut warnings = Vec::new();
        prepare_history(home.path(), &mut warnings).unwrap();
        assert!(warnings[0].contains("hist-sql"));
        let entry = &store.list().unwrap()[0];
        assert!(!entry.formats.iter().any(|format| format == "srt"));
        let detail = store.get("hist-sql").unwrap().unwrap();
        assert_eq!(detail.text, "Synthetic SQLite migration");
        assert!(detail.segments.is_empty());
        assert!(detail.subtitle_cues.is_empty());
        let assignment = DaemonHistorySpeakerAssignment::anonymous("SPEAKER_00".into());
        assert!(matches!(
            store.assign_speakers("hist-sql", 0, &[assignment]),
            Err(DaemonHistoryStoreError::CorruptTimeline { .. })
        ));
        let replacement = crate::api::backend::Transcription {
            text: "must not replace".into(),
            ..Default::default()
        };
        assert!(matches!(
            store.replace_transcript("hist-sql", 0, &replacement),
            Err(DaemonHistoryStoreError::CorruptTimeline { .. })
        ));
        assert_eq!(store.get("hist-sql").unwrap().unwrap().text, detail.text);
        let conn = Connection::open(store.db_path()).unwrap();
        let original: String = conn
            .query_row("SELECT segments_json FROM history_entries", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(original, "[broken");
    }

    #[test]
    fn daemon_history_store_rejects_future_schema_without_writes() {
        let home = tempfile::tempdir().unwrap();
        let store = DaemonHistoryStore::open(home.path());
        fs::create_dir_all(&store.root).unwrap();
        let conn = Connection::open(store.db_path()).unwrap();
        conn.pragma_update(None, "user_version", HISTORY_SCHEMA_VERSION + 1)
            .unwrap();
        drop(conn);
        let before = fs::read(store.db_path()).unwrap();
        assert!(matches!(
            prepare_history(home.path(), &mut Vec::new()),
            Err(DaemonHistoryStoreError::UnsupportedVersion { .. })
        ));
        assert!(matches!(
            store.list(),
            Err(DaemonHistoryStoreError::UnsupportedVersion { .. })
        ));
        assert_eq!(fs::read(store.db_path()).unwrap(), before);
    }
}
