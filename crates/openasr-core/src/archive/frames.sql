CREATE TABLE gaps(
    session TEXT NOT NULL,
    track TEXT NOT NULL CHECK(track IN ('mic','system')),
    start_ms INTEGER NOT NULL CHECK(start_ms>=0),
    end_ms INTEGER NOT NULL CHECK(end_ms>start_ms),
    kind TEXT NOT NULL CHECK(kind IN ('silence','device','pause','overflow','clock')),
    UNIQUE(session,track,start_ms,end_ms,kind)
) STRICT;
CREATE INDEX gap_timeline ON gaps(start_ms,end_ms);
