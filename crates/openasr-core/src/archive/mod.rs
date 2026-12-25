//! Local recording archive. Use a dedicated, private directory on a local filesystem.
mod codec;
mod erase;
mod frames;
mod queue;
#[cfg(test)]
mod search_tests;
mod storage;
#[cfg(test)]
mod tests;
mod timed;

pub use codec::{Recorder, RecordingOptions};
pub use erase::ErasureReport;
pub use frames::{ARCHIVE_VERSION, FrameInput, FrameTap, FrameView, FrameWorker, Gap, GapKind};
pub use queue::{Backlog, Lease};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
};
pub use timed::TextSpan;

#[derive(Debug, thiserror::Error)]
pub enum ArchiveError {
    #[error(
        "window deletion refused: it would remove text outside the window ({indivisible_segments} untimed segments, {crossing_spans} crossing spans); explicit permission required"
    )]
    TextExpansionRequired {
        indivisible_segments: u64,
        crossing_spans: u64,
    },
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
    pub verified_ms: Option<i64>,
}
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub keyword: Option<String>,
    #[serde(default)]
    pub keywords: Vec<String>,
    pub context: Option<u32>,
    pub speaker: Option<String>,
    pub track: Option<Track>,
    pub session: Option<String>,
    pub id: Option<String>,
    pub limit: Option<u32>,
    pub offset: Option<u32>,
}
impl Query {
    /// Validate the query options as [`Archive::query`] does, without opening an archive.
    pub fn validate(&self) -> StoreResult<()> {
        if !(1..=1000).contains(&self.limit.unwrap_or(100)) {
            return Err(Invalid("limit"));
        }
        window(self.start_ms.unwrap_or(0), self.end_ms.unwrap_or(MAX_MS))?;
        if let Some(id) = &self.id {
            check_id(id)?;
        }
        for s in [&self.session, &self.speaker].into_iter().flatten() {
            label(s)?;
        }
        if self.context.is_some_and(|n| n > 49 || self.id.is_none()) {
            return Err(Invalid("context"));
        }
        if self.keywords.len() + usize::from(self.keyword.is_some()) > 32 {
            return Err(Invalid("keyword count"));
        }
        for word in self.keyword.iter().chain(&self.keywords) {
            label(word)?;
        }
        Ok(())
    }

    fn select_sql(&self, has_phrases: bool, has_short: bool) -> String {
        let exact_id = self.id.is_some() && self.context.unwrap_or(0) == 0;
        let (context, scope) = if exact_id {
            // Resolve the unique segment ID to its integer primary key before filtering.
            ("", "seq=(SELECT seq FROM segments WHERE id=?4)")
        } else {
            (
                "WITH anchor AS (
                    SELECT id,session,start_ms FROM segments WHERE id=?4 AND staged=0 AND end_ms IS NOT NULL
                    AND end_ms>?2 AND start_ms<?3
                 ), preceding AS (
                    SELECT s.id FROM segments s JOIN anchor a USING(session)
                    WHERE s.staged=0 AND s.end_ms IS NOT NULL AND (s.start_ms,s.id)<(a.start_ms,a.id)
                    ORDER BY s.start_ms DESC,s.id DESC LIMIT ?10
                 ), following AS (
                    SELECT s.id FROM segments s JOIN anchor a USING(session)
                    WHERE s.staged=0 AND s.end_ms IS NOT NULL AND (s.start_ms,s.id)>(a.start_ms,a.id)
                    ORDER BY s.start_ms,s.id LIMIT ?10
                 )",
                "(?4 IS NULL OR id=?4 OR (?10>0 AND (id IN preceding OR id IN following)))",
            )
        };
        // For exact IDs, probe FTS only for the selected row. Otherwise keep the
        // indexed-only plan free of OR so SQLite can seek directly by rowid.
        // Sub-trigram literals stream in timeline order after scope filters.
        let indexed = if exact_id {
            "EXISTS(SELECT 1 FROM words WHERE words MATCH ?9 AND words.rowid=segments.seq)"
        } else {
            "rowid IN (SELECT rowid FROM words WHERE words MATCH ?9)"
        };
        let fallback =
            "EXISTS(SELECT 1 FROM json_each(?8) WHERE instr(lower(segments.text),value)>0)";
        let predicate = match (has_phrases, has_short) {
            (false, false) => String::new(),
            (true, false) => format!("AND {indexed}"),
            (false, true) => format!("AND text IS NOT NULL AND {fallback}"),
            (true, true) => format!("AND text IS NOT NULL AND ({indexed} OR {fallback})"),
        };
        format!(
            "{context}
             SELECT id,session,track,start_ms,end_ms,offset_minutes,text,speaker,audio,
             (SELECT verified_ms FROM jobs WHERE segment_id=segments.id)
             FROM segments WHERE staged=0 AND end_ms IS NOT NULL AND (NOT ?1 OR text IS NULL)
             AND end_ms>?2 AND start_ms<?3 AND {scope}
             AND (?5 IS NULL OR session=?5) AND (?6 IS NULL OR track=?6)
             AND (?7 IS NULL OR speaker=?7)
             {predicate}
             ORDER BY start_ms,id LIMIT ?11 OFFSET ?12"
        )
    }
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
    /// Check the same timeline scope before transcript-only filters and pagination.
    pub fn has_pending(&self, q: &Query) -> StoreResult<bool> {
        let scope = Query {
            keyword: None,
            keywords: Vec::new(),
            speaker: None,
            offset: None,
            limit: Some(1),
            ..q.clone()
        };
        Ok(!self.select(&scope, true)?.is_empty())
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
        q.validate()?;
        let mut short = Vec::new();
        let mut phrases = Vec::new();
        for word in q.keyword.iter().chain(&q.keywords) {
            if word.chars().nth(2).is_none() {
                short.push(word.to_ascii_lowercase());
            } else {
                phrases.push(format!("\"{}\"", word.replace('"', "\"\"")));
            }
        }
        short.sort_unstable();
        short.dedup();
        phrases.sort_unstable();
        phrases.dedup();
        let phrase = phrases.join(" OR ");
        let literals = serde_json::to_string(&short).map_err(|_| Invalid("keywords"))?;
        let db = self.connect(false)?;
        let mut stmt = db.prepare(&q.select_sql(!phrases.is_empty(), !short.is_empty()))?;
        let rows = stmt.query_map(
            params![
                pending,
                q.start_ms.unwrap_or(0),
                q.end_ms.unwrap_or(MAX_MS),
                q.id,
                q.session,
                q.track.map(Track::label),
                q.speaker,
                literals,
                phrase,
                q.context.unwrap_or(0),
                q.limit.unwrap_or(100),
                q.offset.unwrap_or(0)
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
                    verified_ms: r.get(9)?,
                })
            },
        )?;
        Ok(rows.collect::<Result<_, _>>()?)
    }
    pub fn audio_path(&self, id: &str) -> StoreResult<PathBuf> {
        check_id(id)?;
        let db = self.connect(false)?;
        db.query_row(
            "SELECT 1 FROM segments WHERE id=? AND staged=0 AND audio AND end_ms IS NOT NULL",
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
        self.complete_unleased(id, text, speaker)
    }
    pub fn reclaim(&self, id: &str) -> StoreResult<()> {
        check_id(id)?;
        self.update(|tx| {
            if tx.execute(
                "UPDATE segments SET audio=0 WHERE id=? AND staged=0 AND text IS NOT NULL AND audio
                 AND EXISTS (SELECT 1 FROM jobs WHERE segment_id=segments.id AND verified_ms IS NOT NULL)",
                [id],
            )? != 1
            {
                return Err(Invalid("not reclaimable"));
            }
            Ok(())
        })
    }
    fn part(&self, id: &str) -> StoreResult<PathBuf> {
        check_id(id)?;
        self.child(&format!("{id}.part"))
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
        self.begin(session, track, start_ms, offset_minutes, false)
    }
    pub(super) fn begin_staged(
        &self,
        session: &str,
        track: Track,
        start_ms: i64,
        offset_minutes: i32,
    ) -> StoreResult<AudioFile> {
        self.begin(session, track, start_ms, offset_minutes, true)
    }
    fn begin(
        &self,
        session: &str,
        track: Track,
        start_ms: i64,
        offset_minutes: i32,
        staged: bool,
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
        let path = self.part(&id)?;
        if path.try_exists()? || self.audio(&id)?.try_exists()? {
            return Err(Invalid("audio collision"));
        }
        // Commit intent before creating any audio. A missing file after a crash is
        // an empty recording; a removed row must never be recreated by finish().
        db.execute(
            "INSERT INTO segments(id,session,track,start_ms,offset_minutes,day,staged)
             VALUES(?1,?2,?3,?4,?5,date(?4/1000 + ?5*60,'unixepoch'),?6)",
            params![id, session, track.label(), start_ms, offset_minutes, staged],
        )?;
        let file = storage::private_file(&path)?;
        file.try_lock().map_err(io::Error::from)?;
        self.sync_directory()?;
        Ok(AudioFile {
            file,
            archive: self.clone(),
            start_ms,
            id,
            staged,
            written: 0,
        })
    }
}

pub(super) struct AudioFile {
    file: File,
    archive: Archive,
    start_ms: i64,
    id: String,
    staged: bool,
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
pub(super) fn decode_clip(path: &Path) -> StoreResult<Vec<i16>> {
    codec::decode_clip(&mut File::open(path)?)
}
impl AudioFile {
    pub(super) fn checkpoint(&mut self) -> StoreResult<()> {
        self.file.sync_data()?;
        Ok(())
    }
    pub(super) fn finish(self, end_ms: i64) -> StoreResult<()> {
        self.seal(end_ms, false).map(|_| ())
    }
    pub(super) fn finish_staged(self, end_ms: i64) -> StoreResult<String> {
        self.seal(end_ms, true)
    }
    fn seal(mut self, end_ms: i64, staged: bool) -> StoreResult<String> {
        window(self.start_ms, end_ms)?;
        if self.staged != staged || self.written == 0 {
            return Err(Invalid("recording state"));
        }
        self.file.sync_all()?;
        let samples = codec::validated_sample_count(&mut self.file)?;
        if samples.div_ceil(16) as i64 != end_ms - self.start_ms {
            return Err(Invalid("recording duration"));
        }
        self.archive.update(|tx| {
            let path = self.archive.part(&self.id)?;
            let dest = self.archive.audio(&self.id)?;
            if path.metadata()?.len() != self.written || dest.try_exists()? {
                return Err(Invalid("audio changed"));
            }
            std::fs::rename(path, dest)?;
            self.archive.sync_directory()?;
            publish(tx, &self.id, end_ms)
        })?;
        Ok(self.id)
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
