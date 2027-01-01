-- v0.1.10 DaemonHistoryStore::record output, SQL dump (synthetic; stable ID).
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
            formats TEXT NOT NULL,
            preview TEXT NOT NULL,
            text TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS history_entries_created_at_idx
            ON history_entries (created_at_unix_seconds DESC, id DESC);
        CREATE INDEX IF NOT EXISTS history_entries_kind_idx ON history_entries (kind);
        CREATE VIRTUAL TABLE IF NOT EXISTS history_entries_fts USING fts5(
            id UNINDEXED,
            search_text,
            tokenize = 'trigram'
        );
INSERT INTO history_entries VALUES ('hist-sql', 'file', 'whisper-small', 1798692791, NULL, 1.0, 'text', 0, 'recorded', '["srt","text"]', 'Synthetic SQLite migration', 'Synthetic SQLite migration');
INSERT INTO history_entries_fts VALUES ('hist-sql', 'whisper-small  Synthetic SQLite migration');
