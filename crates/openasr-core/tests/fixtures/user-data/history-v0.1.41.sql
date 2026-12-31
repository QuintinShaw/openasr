-- v0.1.41 DaemonHistoryStore::record output, SQL dump (synthetic; stable ID).
CREATE TABLE IF NOT EXISTS history_entries (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at_unix_seconds INTEGER NOT NULL,
            source_name TEXT,
            duration_seconds REAL,
            output_format TEXT,
            diarization_active INTEGER,
            provenance TEXT,
            -- Legacy: written for schema/back-compat continuity (NOT NULL) but
            -- no longer trusted by any read path. Rows written under 0.1.10 and
            -- earlier persisted a build-time `ResponseFormat::ALL` here that
            -- overclaimed srt/vtt for text-only rows; every read now derives
            -- `formats` from `segments_json` instead (see `ENTRY_COLUMNS` /
            -- `row_to_entry`), so old and new rows report equally honest
            -- formats regardless of what this column says.
            formats TEXT NOT NULL,
            preview TEXT NOT NULL,
            text TEXT NOT NULL,
            segments_json TEXT,
            revision INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS history_entries_created_at_idx
            ON history_entries (created_at_unix_seconds DESC, id DESC);
        CREATE INDEX IF NOT EXISTS history_entries_kind_idx ON history_entries (kind);
        CREATE VIRTUAL TABLE IF NOT EXISTS history_entries_fts USING fts5(
            id UNINDEXED,
            search_text,
            tokenize = 'trigram'
        );
INSERT INTO history_entries VALUES ('hist-sql', 'file', 'whisper-small', 1798692793, NULL, 1.0, 'text', 0, 'recorded', '["json","markdown","srt","text","vtt"]', 'Synthetic SQLite migration', 'Synthetic SQLite migration', '{"segments":[{"start":0.0,"end":1.0,"text":"Synthetic SQLite migration"}],"timeline_quality":"native_approximate","timeline_degraded_reason":"synthetic"}', 0);
INSERT INTO history_entries_fts VALUES ('hist-sql', 'whisper-small  Synthetic SQLite migration');
