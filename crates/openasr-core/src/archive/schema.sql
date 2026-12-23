BEGIN IMMEDIATE;
CREATE TABLE segments(
    seq INTEGER PRIMARY KEY,
    id TEXT UNIQUE NOT NULL,
    session TEXT NOT NULL,
    track TEXT NOT NULL CHECK(track IN ('mic','system')),
    start_ms INTEGER NOT NULL,
    end_ms INTEGER CHECK(end_ms>start_ms),
    offset_minutes INTEGER NOT NULL,
    day TEXT NOT NULL,
    text TEXT,
    speaker TEXT,
    staged INTEGER NOT NULL DEFAULT 0 CHECK(staged IN (0,1)),
    audio INTEGER NOT NULL DEFAULT 1
) STRICT;
CREATE TABLE text_spans(
    segment_id TEXT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    start_ms INTEGER NOT NULL CHECK(start_ms>=0),
    end_ms INTEGER NOT NULL CHECK(end_ms>start_ms),
    text TEXT NOT NULL,
    PRIMARY KEY(segment_id,start_ms)
) STRICT, WITHOUT ROWID;
CREATE INDEX timeline ON segments(start_ms,id);
CREATE INDEX daily ON segments(day,start_ms,id);
CREATE INDEX unfinished ON segments(end_ms) WHERE end_ms IS NULL;
CREATE INDEX backlog ON segments(start_ms,id) WHERE text IS NULL;
-- Reserved for optional local embeddings. No vectors or model required.
CREATE TABLE embeddings(
    segment_id TEXT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    model TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(segment_id,model)
) STRICT;
CREATE VIRTUAL TABLE words USING fts5(text, tokenize='trigram');
INSERT INTO words(words,rank) VALUES('secure-delete',1);
-- Commit file work alongside the authoritative change. Replaying either
-- queue after interruption is idempotent and stores no transcript copies.
CREATE TABLE anomalies(id TEXT NOT NULL, kind TEXT NOT NULL, PRIMARY KEY(id,kind)) STRICT;
CREATE TABLE dirty(day TEXT PRIMARY KEY) STRICT;
CREATE TABLE garbage(id TEXT PRIMARY KEY) STRICT;
CREATE TRIGGER completed AFTER UPDATE OF text ON segments BEGIN
    INSERT INTO words(rowid,text) VALUES(new.seq,new.text);
    INSERT OR IGNORE INTO dirty VALUES(new.day);
END;
CREATE TRIGGER reclaimed AFTER UPDATE OF audio ON segments BEGIN
    INSERT INTO garbage VALUES(new.id);
    INSERT OR IGNORE INTO dirty SELECT new.day WHERE new.text IS NOT NULL;
END;
CREATE TRIGGER erased AFTER DELETE ON segments BEGIN
    DELETE FROM words WHERE rowid=old.seq;
    INSERT OR IGNORE INTO dirty SELECT old.day WHERE old.text IS NOT NULL;
    INSERT OR IGNORE INTO garbage SELECT old.id WHERE old.audio;
END;
PRAGMA application_id=0x4f415243; -- OARC
PRAGMA user_version=2;
