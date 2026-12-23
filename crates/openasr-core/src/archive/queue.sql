-- No cascading FK: a deleted id must outlive its segment to fence late workers.
CREATE TABLE jobs(
    segment_id TEXT PRIMARY KEY,
    state TEXT NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','running','retry','committed','failed','deleted')),
    attempt INTEGER NOT NULL DEFAULT 0,
    progress_ms INTEGER NOT NULL DEFAULT 0,
    ready_ms INTEGER NOT NULL DEFAULT 0,
    token TEXT,
    lease_ms INTEGER,
    expires_ms INTEGER,
    last_error TEXT CHECK(last_error IN ('timeout','worker')),
    last_progress_ms INTEGER,
    verified_ms INTEGER,
    CHECK((state='running') = (token IS NOT NULL)),
    CHECK((state='committed') = (verified_ms IS NOT NULL))
) STRICT;
CREATE INDEX expiring_jobs ON jobs(expires_ms) WHERE state='running';
CREATE INDEX ready_jobs ON jobs(state,ready_ms) WHERE state IN ('pending','retry');
CREATE TRIGGER enqueue AFTER UPDATE OF end_ms,staged ON segments
WHEN new.end_ms IS NOT NULL AND new.staged=0 AND (old.end_ms IS NULL OR old.staged=1)
BEGIN
    INSERT INTO jobs(segment_id) VALUES(new.id);
END;
CREATE TRIGGER forget_job AFTER DELETE ON segments BEGIN
    UPDATE jobs SET state='deleted',attempt=0,progress_ms=0,ready_ms=0,
        last_error=NULL,last_progress_ms=NULL,token=NULL,lease_ms=NULL,expires_ms=NULL,verified_ms=NULL WHERE segment_id=old.id;
END;
