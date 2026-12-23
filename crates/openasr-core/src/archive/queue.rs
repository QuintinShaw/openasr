use super::{Archive, Entry, Invalid, MAX_MS, StoreResult, Track, check_id, label, window};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(test)]
mod tests;

pub struct Lease {
    pub entry: Entry,
    pub token: String,
    pub attempt: u32,
    /// Durable high-water mark, relative to the segment start, not partial text.
    pub progress_ms: i64,
    /// Initial deadline. Checkpoints renew the deadline in the database.
    pub expires_ms: i64,
}

#[derive(Default, Debug, Serialize)]
pub struct Backlog {
    pub pending: u64,
    pub running: u64,
    pub retry: u64,
    pub failed: u64,
    pub committed: u64,
    pub deleted: u64,
    /// Unfinished segments, including retries and terminal failures.
    pub total_duration_ms: u64,
    pub oldest_ms: Option<i64>,
    pub last_success_ms: Option<i64>,
}

fn clock(now: i64) -> StoreResult<()> {
    if !(0..=MAX_MS).contains(&now) {
        return Err(Invalid("queue clock"));
    }
    Ok(())
}

fn changed(n: usize) -> StoreResult<()> {
    if n != 1 {
        return Err(Invalid("stale lease or wrong job state"));
    }
    Ok(())
}

// Failure and worker death share a budget. For expiry the delay starts at
// the deadline, not the next poll (the archive may have been offline for days).
fn reschedule(db: &Connection, now: i64, lease: Option<&Lease>) -> StoreResult<usize> {
    let n = db.execute(
        RESCHEDULE,
        params![
            now,
            lease.map(|l| &l.entry.id),
            lease.map(|l| &l.token),
            MAX_MS
        ],
    )?;
    Ok(n)
}

impl Archive {
    /// Reap expired workers and take the earliest published eligible job.
    pub fn claim(&self, now_ms: i64, lease_ms: i64) -> StoreResult<Option<Lease>> {
        clock(now_ms)?;
        if lease_ms <= 0 || lease_ms > MAX_MS - now_ms {
            return Err(Invalid("lease duration"));
        }
        let expires_ms = now_ms + lease_ms;
        self.update(|db| {
            reschedule(db, now_ms, None)?;
            // Publication order is independent of recording clocks. A delayed
            // retry keeps its place but cannot block ready work during backoff.
            let row = db
                .query_row(NEXT_JOB, [now_ms], |r| {
                    let track = match r.get::<_, String>(2)?.as_str() {
                        "mic" => Track::Mic,
                        "system" => Track::System,
                        _ => return Err(rusqlite::Error::InvalidQuery),
                    };
                    Ok((
                        Entry {
                            id: r.get(0)?,
                            session: r.get(1)?,
                            track,
                            start_ms: r.get(3)?,
                            end_ms: r.get(4)?,
                            offset_minutes: r.get(5)?,
                            text: None,
                            speaker: None,
                            audio_available: true,
                            verified_ms: None,
                        },
                        r.get::<_, u32>(6)?,
                        r.get::<_, i64>(7)?,
                    ))
                })
                .optional()?;
            let Some((entry, attempt, progress_ms)) = row else {
                return Ok(None);
            };
            check_id(&entry.id)?;
            window(entry.start_ms, entry.end_ms)?;
            let attempt = attempt.checked_add(1).ok_or(Invalid("attempt"))?;
            let mut bytes = [0; 16];
            getrandom::fill(&mut bytes).map_err(|_| Invalid("random source"))?;
            let token = hex::encode(bytes);
            changed(db.execute(
                TAKE_LEASE,
                params![attempt, token, lease_ms, expires_ms, entry.id],
            )?)?;
            Ok(Some(Lease {
                entry,
                token,
                attempt,
                progress_ms,
                expires_ms,
            }))
        })
    }

    /// Decode mono 16 kHz PCM without exporting an intermediate audio file.
    pub fn lease_samples(&self, lease: &Lease, now_ms: i64) -> StoreResult<Vec<i16>> {
        clock(now_ms)?;
        check_id(&lease.entry.id)?;
        let db = self.connect(false)?;
        let mut valid = db.prepare(
            "SELECT 1 FROM jobs WHERE state='running' AND segment_id=?1 AND token=?2
             AND ?3>=expires_ms-lease_ms AND ?3<expires_ms",
        )?;
        let mut verify = || -> StoreResult<()> {
            if !valid.exists(params![lease.entry.id, lease.token, now_ms])? {
                return Err(Invalid("stale lease"));
            }
            Ok(())
        };
        verify()?;
        let samples = super::decode_clip(&self.audio_path(&lease.entry.id)?)?;
        // Deletion or preemption may have won during the unlocked decode.
        verify()?;
        Ok(samples)
    }

    pub fn checkpoint(&self, lease: &Lease, now_ms: i64, progress_ms: i64) -> StoreResult<()> {
        clock(now_ms)?;
        self.update(|db| {
            changed(db.execute(
                CHECKPOINT,
                params![progress_ms, now_ms, lease.entry.id, lease.token, MAX_MS],
            )?)
        })
    }

    /// Yield to foreground work without consuming a retry or losing the checkpoint.
    pub fn release(&self, lease: &Lease, now_ms: i64) -> StoreResult<()> {
        clock(now_ms)?;
        self.update(|db| {
            changed(db.execute(RELEASE, params![lease.entry.id, lease.token, now_ms])?)
        })
    }

    /// Never persist inference diagnostics: they may contain private audio paths or text.
    pub fn fail(&self, lease: &Lease, now_ms: i64, _reason: &str) -> StoreResult<()> {
        clock(now_ms)?;
        self.update(|db| changed(reschedule(db, now_ms, Some(lease))?))
    }

    /// A lost lease is not a storage failure. Return false if fenced out.
    pub fn fail_if_current(&self, lease: &Lease, now_ms: i64) -> StoreResult<bool> {
        clock(now_ms)?;
        self.update(|db| Ok(reschedule(db, now_ms, Some(lease))? == 1))
    }

    /// Terminal failures in publication order, without worker diagnostics.
    pub fn failed_ids(&self, offset: u32, limit: u32) -> StoreResult<Vec<String>> {
        if !(1..=100).contains(&limit) {
            return Err(Invalid("failed jobs limit"));
        }
        let db = self.connect(false)?;
        let mut stmt = db.prepare(
            "SELECT segment_id FROM jobs WHERE state='failed' ORDER BY rowid LIMIT ? OFFSET ?",
        )?;
        let ids = stmt.query_map(params![limit, offset], |r| r.get(0))?;
        ids.map(|row| {
            let id: String = row?;
            check_id(&id)?;
            Ok(id)
        })
        .collect()
    }

    pub fn retry_failed(&self, id: &str) -> StoreResult<()> {
        check_id(id)?;
        self.update(|db| changed(db.execute(RETRY_FAILED, [id])?))
    }

    pub fn commit(
        &self,
        lease: &Lease,
        now_ms: i64,
        text: &str,
        speaker: Option<&str>,
    ) -> StoreResult<()> {
        self.commit_with_spans(lease, now_ms, text, speaker, &[])
    }

    pub(super) fn commit_with_spans(
        &self,
        lease: &Lease,
        now_ms: i64,
        text: &str,
        speaker: Option<&str>,
        spans: &[super::TextSpan],
    ) -> StoreResult<()> {
        self.finish_job(
            &lease.entry.id,
            Some(&lease.token),
            now_ms,
            text,
            speaker,
            spans,
        )
    }

    pub(super) fn complete_unleased(
        &self,
        id: &str,
        text: &str,
        speaker: Option<&str>,
    ) -> StoreResult<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Invalid("queue clock"))?;
        self.finish_job(
            id,
            None,
            i64::try_from(now.as_millis()).map_err(|_| Invalid("queue clock"))?,
            text,
            speaker,
            &[],
        )
    }

    fn finish_job(
        &self,
        id: &str,
        token: Option<&str>,
        now: i64,
        text: &str,
        speaker: Option<&str>,
        spans: &[super::TextSpan],
    ) -> StoreResult<()> {
        clock(now)?;
        check_id(id)?;
        if text.trim().is_empty() || text.len() > 65536 || text.contains('\0') {
            return Err(Invalid("transcript"));
        }
        if let Some(s) = speaker {
            label(s)?;
        }
        self.update(|db| {
            changed(db.execute(TRANSCRIBE, params![text, speaker, id])?)?;
            // Read back the triggered FTS row and authoritative time range before
            // granting reclaim eligibility. Any failed fence rolls both writes back.
            changed(db.execute(VERIFY, params![now, id, token, MAX_MS, text])?)?;
            super::timed::save_spans(db, id, spans)
        })
    }

    pub fn backlog(&self) -> StoreResult<Backlog> {
        let db = self.connect(false)?;
        Ok(db.query_row(BACKLOG, [], |r| {
            let count = |index: usize| {
                let value: i64 = r.get(index)?;
                u64::try_from(value)
                    .map_err(|_| rusqlite::Error::IntegralValueOutOfRange(index, value))
            };
            Ok(Backlog {
                pending: count(0)?,
                running: count(1)?,
                retry: count(2)?,
                failed: count(3)?,
                committed: count(4)?,
                deleted: count(5)?,
                total_duration_ms: count(6)?,
                oldest_ms: r.get(7)?,
                last_success_ms: r.get(8)?,
            })
        })?)
    }
}

const RESCHEDULE: &str =
    "UPDATE jobs SET state=CASE WHEN attempt>=3 THEN 'failed' ELSE 'retry' END,
    last_error=CASE WHEN ?2 IS NULL THEN 'timeout' ELSE 'worker' END,
    ready_ms=min(?4, min(?1,expires_ms)+1000*attempt),token=NULL,lease_ms=NULL,expires_ms=NULL
    WHERE state='running' AND ((?2 IS NULL AND expires_ms<=?1) OR
    (segment_id=?2 AND token=?3 AND ?1>=expires_ms-lease_ms AND ?1<expires_ms))";

const NEXT_JOB: &str = "SELECT j.segment_id,s.session,s.track,s.start_ms,s.end_ms,s.offset_minutes,j.attempt,j.progress_ms
    FROM jobs j JOIN segments s ON s.id=j.segment_id WHERE j.state IN ('pending','retry')
    AND j.ready_ms<=? AND s.audio AND NOT s.staged AND s.text IS NULL AND s.end_ms IS NOT NULL
    ORDER BY j.rowid LIMIT 1";

const TAKE_LEASE: &str =
    "UPDATE jobs SET state='running',attempt=?,token=?,lease_ms=?,expires_ms=? WHERE segment_id=?";

const CHECKPOINT: &str = "UPDATE jobs SET last_progress_ms=CASE WHEN ?1>progress_ms THEN ?2 ELSE last_progress_ms END,
    progress_ms=?1,expires_ms=?2+lease_ms
    WHERE state='running' AND segment_id=?3 AND token=?4 AND ?2>=expires_ms-lease_ms AND ?2<expires_ms
    AND lease_ms<=?5-?2 AND ?1 BETWEEN progress_ms AND
    (SELECT end_ms-start_ms FROM segments WHERE id=?3)";

const RELEASE: &str = "UPDATE jobs SET state='pending',attempt=attempt-1,ready_ms=0,
    token=NULL,lease_ms=NULL,expires_ms=NULL
    WHERE state='running' AND segment_id=?1 AND token=?2 AND ?3>=expires_ms-lease_ms AND ?3<expires_ms";

const RETRY_FAILED: &str = "UPDATE jobs SET state='pending',last_error=NULL,last_progress_ms=NULL,attempt=0,progress_ms=0,ready_ms=0
    WHERE segment_id=? AND state='failed'
    AND EXISTS(SELECT 1 FROM segments WHERE id=jobs.segment_id AND audio)";

const TRANSCRIBE: &str = "UPDATE segments SET text=?1,speaker=?2 WHERE id=?3 AND NOT staged
    AND end_ms IS NOT NULL AND text IS NULL";

const VERIFY: &str = "UPDATE jobs SET state='committed',last_error=NULL,last_progress_ms=?1,verified_ms=?1,token=NULL,lease_ms=NULL,expires_ms=NULL
    WHERE segment_id=?2 AND ((?3 IS NULL AND state='pending') OR (state='running' AND token=?3
    AND ?1>=expires_ms-lease_ms AND ?1<expires_ms)) AND EXISTS (
    SELECT 1 FROM segments s JOIN words w ON w.rowid=s.seq WHERE s.id=?2
    AND s.start_ms>=0 AND s.start_ms<s.end_ms AND s.end_ms<=?4 AND s.text=?5 AND w.text=?5)";

const BACKLOG: &str =
    "SELECT count(*) FILTER(WHERE state='pending'),count(*) FILTER(WHERE state='running'),
    count(*) FILTER(WHERE state='retry'),count(*) FILTER(WHERE state='failed'),
    count(*) FILTER(WHERE state='committed'),count(*) FILTER(WHERE state='deleted'),
    coalesce(sum(end_ms-start_ms) FILTER(WHERE state NOT IN ('committed','deleted')),0),
    min(start_ms) FILTER(WHERE state NOT IN ('committed','deleted')),max(verified_ms)
    FROM jobs LEFT JOIN segments ON segments.id=jobs.segment_id";
