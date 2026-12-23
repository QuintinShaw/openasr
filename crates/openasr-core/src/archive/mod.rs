//! Local recording archive. Use a dedicated, private directory on a local filesystem.
mod codec;
mod storage;
#[cfg(test)]
mod tests;

pub use codec::{Recorder, RecordingOptions};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, thiserror::Error)]
pub enum ArchiveError {
    #[error("invalid archive: {0}")]
    Invalid(&'static str),
    #[error("audio codec: {0}")]
    Codec(String),
    #[error("archive I/O error")]
    Io(#[from] io::Error),
    #[error("archive database error")]
    Database(#[from] rusqlite::Error),
}
use ArchiveError::Invalid;
type StoreResult<T> = Result<T, ArchiveError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Track {
    Mic,
    System,
}
impl Track {
    fn label(self) -> &'static str {
        match self {
            Self::Mic => "mic",
            Self::System => "system",
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub id: String,
    pub session: String,
    pub track: Track,
    pub start_ms: i64,
    pub end_ms: i64,
    pub offset_minutes: i32,
    pub text: Option<String>,
    pub speaker: Option<String>,
    pub audio_available: bool,
}
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub keyword: Option<String>,
    pub speaker: Option<String>,
    pub track: Option<Track>,
    pub session: Option<String>,
    pub id: Option<String>,
    pub limit: Option<u32>,
}
#[derive(Clone, Debug)]
pub struct Archive {
    root: PathBuf,
    read_only: bool,
}

fn check_id(id: &str) -> StoreResult<()> {
    if id.len() != 32
        || !id
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(Invalid("segment id"));
    }
    Ok(())
}
fn label(s: &str) -> StoreResult<()> {
    if s.trim().is_empty() || s.len() > 256 || s.chars().any(char::is_control) {
        return Err(Invalid("metadata"));
    }
    Ok(())
}
// Leave a day of headroom for the local UTC offset in SQLite's calendar.
const MAX_MS: i64 = 253_402_214_399_999;
fn window(start: i64, end: i64) -> StoreResult<()> {
    if start < 0 || start >= end || end > MAX_MS {
        return Err(Invalid("time range"));
    }
    Ok(())
}

impl Archive {
    pub fn open(root: &Path) -> StoreResult<Self> {
        Self::initialize(root, false)
    }
    /// Never create, recover, or modify the archive (including derived files).
    pub fn open_read_only(root: &Path) -> StoreResult<Self> {
        Self::initialize(root, true)
    }
    pub fn query(&self, q: &Query) -> StoreResult<Vec<Entry>> {
        self.select(q, false)
    }
    pub fn pending(&self, limit: u32) -> StoreResult<Vec<Entry>> {
        self.select(
            &Query {
                limit: Some(limit),
                ..Query::default()
            },
            true,
        )
    }
    fn select(&self, q: &Query, pending: bool) -> StoreResult<Vec<Entry>> {
        let limit = q.limit.unwrap_or(100);
        if !(1..=1000).contains(&limit) {
            return Err(Invalid("limit"));
        }
        window(q.start_ms.unwrap_or(0), q.end_ms.unwrap_or(MAX_MS))?;
        if let Some(id) = &q.id {
            check_id(id)?
        }
        for s in [&q.session, &q.speaker, &q.keyword].into_iter().flatten() {
            label(s)?
        }
        let phrase = q
            .keyword
            .as_ref()
            .map(|s| format!("\"{}\"", s.replace('"', "\"\"")));
        let db = self.connect(false)?;
        let mut stmt = db.prepare(
            "SELECT id,session,track,start_ms,end_ms,offset_minutes,text,speaker,audio
             FROM segments WHERE end_ms IS NOT NULL AND (NOT ?1 OR text IS NULL)
             AND end_ms>?2 AND start_ms<?3 AND (?4 IS NULL OR id=?4)
             AND (?5 IS NULL OR session=?5) AND (?6 IS NULL OR track=?6)
             AND (?7 IS NULL OR speaker=?7)
             AND (?8 IS NULL OR rowid IN (SELECT rowid FROM words WHERE words MATCH ?9)
                  OR instr(text,?8)>0)
             ORDER BY start_ms,id LIMIT ?10",
        )?;
        let rows = stmt.query_map(
            params![
                pending,
                q.start_ms.unwrap_or(0),
                q.end_ms.unwrap_or(MAX_MS),
                q.id,
                q.session,
                q.track.map(Track::label),
                q.speaker,
                q.keyword,
                phrase,
                limit
            ],
            |r| {
                let track = match r.get::<_, String>(2)?.as_str() {
                    "mic" => Track::Mic,
                    "system" => Track::System,
                    _ => return Err(rusqlite::Error::InvalidQuery),
                };
                Ok(Entry {
                    id: r.get(0)?,
                    session: r.get(1)?,
                    track,
                    start_ms: r.get(3)?,
                    end_ms: r.get(4)?,
                    offset_minutes: r.get(5)?,
                    text: r.get(6)?,
                    speaker: r.get(7)?,
                    audio_available: r.get(8)?,
                })
            },
        )?;
        Ok(rows.collect::<Result<_, _>>()?)
    }
    pub fn audio_path(&self, id: &str) -> StoreResult<PathBuf> {
        check_id(id)?;
        let db = self.connect(false)?;
        db.query_row(
            "SELECT 1 FROM segments WHERE id=? AND audio AND end_ms IS NOT NULL",
            [id],
            |_| Ok(()),
        )?;
        let path = self.audio(id)?;
        if !(1..=MAX_AUDIO).contains(&path.metadata()?.len()) {
            return Err(Invalid("audio size"));
        }
        Ok(path)
    }
    pub fn complete(&self, id: &str, text: &str, speaker: Option<&str>) -> StoreResult<()> {
        check_id(id)?;
        if text.len() > 65536 || text.contains('\0') {
            return Err(Invalid("transcript"));
        }
        if let Some(s) = speaker {
            label(s)?
        }
        self.update(|tx| {
            let changed = tx.execute(
                "UPDATE segments SET text=?1,speaker=?2
                 WHERE id=?3 AND end_ms IS NOT NULL AND text IS NULL",
                params![text, speaker, id],
            )?;
            if changed != 1 {
                return Err(Invalid("not pending"));
            }
            Ok(())
        })
    }
    pub fn reclaim(&self, id: &str) -> StoreResult<()> {
        check_id(id)?;
        self.update(|tx| {
            if tx.execute(
                "UPDATE segments SET audio=0 WHERE id=? AND text IS NOT NULL AND audio",
                [id],
            )? != 1
            {
                return Err(Invalid("not reclaimable"));
            }
            Ok(())
        })
    }
    pub fn delete_segment(&self, id: &str) -> StoreResult<()> {
        check_id(id)?;
        self.update(|tx| {
            if tx.execute("DELETE FROM segments WHERE id=?", [id])? != 1 {
                return Err(Invalid("unknown segment"));
            }
            Ok(())
        })
    }
    /// Open chunks have no known end; conservatively remove any that may overlap.
    pub fn delete_window(&self, start_ms: i64, end_ms: i64) -> StoreResult<u64> {
        window(start_ms, end_ms)?;
        self.update(|tx| {
            Ok(tx.execute(
                "DELETE FROM segments WHERE start_ms<?2 AND (end_ms IS NULL OR end_ms>?1)",
                params![start_ms, end_ms],
            )? as u64)
        })
    }
    fn audio(&self, id: &str) -> StoreResult<PathBuf> {
        check_id(id)?;
        self.child(&format!("{id}.opus"))
    }
    pub(super) fn begin_audio(
        &self,
        session: &str,
        track: Track,
        start_ms: i64,
        offset_minutes: i32,
    ) -> StoreResult<AudioFile> {
        label(session)?;
        window(start_ms, MAX_MS)?;
        if !(-840..=840).contains(&offset_minutes) {
            return Err(Invalid("UTC offset"));
        }
        let mut bytes = [0; 16];
        getrandom::fill(&mut bytes).map_err(|_| Invalid("random source"))?;
        let id = hex::encode(bytes);
        let (_guard, db) = self.writer()?;
        let path = self.audio(&id)?;
        if path.try_exists()? {
            return Err(Invalid("audio collision"));
        }
        // Commit intent before creating any audio. A missing file after a crash is
        // an empty recording; a removed row must never be recreated by finish().
        db.execute(
            "INSERT INTO segments(id,session,track,start_ms,offset_minutes,day)
             VALUES(?1,?2,?3,?4,?5,date(?4/1000 + ?5*60,'unixepoch'))",
            params![id, session, track.label(), start_ms, offset_minutes],
        )?;
        let file = storage::private_file(&path)?;
        file.try_lock().map_err(io::Error::from)?;
        Ok(AudioFile {
            file,
            archive: self.clone(),
            start_ms,
            id,
            written: 0,
        })
    }
}

pub(super) struct AudioFile {
    file: File,
    archive: Archive,
    start_ms: i64,
    id: String,
    written: u64,
}
const MAX_AUDIO: u64 = 512 * 1024 * 1024;
impl Write for AudioFile {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if b.len() as u64 > MAX_AUDIO - self.written {
            return Err(io::Error::other("audio size limit"));
        }
        let n = self.file.write(b)?;
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}
impl AudioFile {
    pub(super) fn finish(self, end_ms: i64) -> StoreResult<()> {
        window(self.start_ms, end_ms)?;
        if self.written == 0 {
            return Err(Invalid("empty recording"));
        }
        self.file.sync_all()?;
        self.archive.update(|tx| {
            let path = self.archive.audio(&self.id)?;
            if path.metadata()?.len() != self.written {
                return Err(Invalid("audio changed"));
            }
            self.archive.sync_directory()?;
            publish(tx, &self.id, end_ms)
        })
    }
}
fn publish(db: &Connection, id: &str, end_ms: i64) -> StoreResult<()> {
    if db.execute(
        "UPDATE segments SET end_ms=? WHERE id=? AND end_ms IS NULL",
        params![end_ms, id],
    )? != 1
    {
        return Err(Invalid("recording removed"));
    }
    Ok(())
}
