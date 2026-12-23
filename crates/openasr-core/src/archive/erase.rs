//! Stop and drain both inputs and invalidate frame taps before erasing. The
//! exclusive recording lock spans crash recovery, clipping and publication.
use super::{
    Archive, Connection, Invalid, StoreResult, Track, check_id, codec, decode_clip, params, window,
};

#[cfg(test)]
mod tests;

mod text;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct ErasureReport {
    pub affected_segments: u64,
    /// Untimed text-only segments removed in full at a partial boundary.
    pub indivisible_segments: u64,
    /// Timed units removed in full despite extending outside the window.
    pub crossing_spans: u64,
}

struct Boundary {
    seq: i64,
    id: String,
    session: String,
    track: Track,
    start: i64,
    end: i64,
    offset: i32,
}

impl Archive {
    pub fn delete_segment(&self, id: &str) -> StoreResult<()> {
        check_id(id)?;
        let _guard = self.deletion_guard()?;
        self.reconcile_for_erase()?;
        self.update_erasure(|tx| {
            self.inactive_part(id)?;
            if tx.execute("DELETE FROM segments WHERE id=? AND staged=0", [id])? != 1 {
                return Err(Invalid("unknown segment"));
            }
            Ok(())
        })
    }

    /// Erase [start_ms, end_ms) on both tracks. Retained audio is clipped and
    /// queued again. Without audio, refuse the entire window if a text unit
    /// cannot be split exactly at a boundary.
    pub fn delete_window(&self, start_ms: i64, end_ms: i64) -> StoreResult<u64> {
        Ok(self
            .delete_window_report(start_ms, end_ms)?
            .affected_segments)
    }

    pub fn delete_window_report(&self, start_ms: i64, end_ms: i64) -> StoreResult<ErasureReport> {
        self.erase_window(start_ms, end_ms, false)
    }

    /// Only after explicit consent: erase crossing ASR units in full when audio
    /// is unavailable. An untimed transcript is one indivisible unit.
    pub fn delete_window_allow_text_expansion(
        &self,
        start_ms: i64,
        end_ms: i64,
    ) -> StoreResult<ErasureReport> {
        self.erase_window(start_ms, end_ms, true)
    }

    fn erase_window(
        &self,
        start_ms: i64,
        end_ms: i64,
        allow_text_expansion: bool,
    ) -> StoreResult<ErasureReport> {
        window(start_ms, end_ms)?;
        let _guard = self.deletion_guard()?;
        self.reconcile_for_erase()?;
        self.ensure_reconciled()?;
        let result = (|| {
            let mut after = 0;
            let mut sources = 0;
            let mut clips = 0;
            loop {
                // Release the read cursor before staging files on a writer.
                let batch = boundaries(&self.connect(false)?, start_ms, end_ms, after, true)?;
                if batch.is_empty() {
                    break;
                }
                for source in batch {
                    after = source.seq;
                    sources += 1;
                    clips += self.clip_boundary(&source, start_ms, end_ms)?;
                }
            }
            self.publish_erasure(start_ms, end_ms, sources, clips, allow_text_expansion)
        })();
        if result.is_err() {
            // A failed encode can leave even an unfinished staged file. Never
            // remove a published clip if only post-commit replay failed.
            self.reconcile_for_erase()?;
        }
        result
    }

    fn clip_boundary(&self, source: &Boundary, start: i64, end: i64) -> StoreResult<usize> {
        let mut clips = 0;
        window(source.start, source.end)?;
        let pcm = decode_clip(&self.audio_path(&source.id)?)?;
        // end_ms rounds up only the final, possibly fractional millisecond.
        if pcm.len().div_ceil(16) as i64 != source.end - source.start {
            return Err(Invalid("archive clip duration mismatch"));
        }
        let stage = |from, to, samples: &[i16]| -> StoreResult<String> {
            let mut file = self.begin_staged(&source.session, source.track, from, source.offset)?;
            codec::encode_clip(&mut file, samples)?;
            file.finish_staged(to)
        };
        if source.start < start {
            let cut = sample_index(start - source.start)?;
            stage(
                source.start,
                start,
                pcm.get(..cut).ok_or(Invalid("clip prefix"))?,
            )?;
            clips += 1;
        }
        if source.end > end {
            let cut = sample_index(end - source.start)?;
            stage(
                end,
                source.end,
                pcm.get(cut..).ok_or(Invalid("clip suffix"))?,
            )?;
            clips += 1;
        }
        Ok(clips)
    }

    fn publish_erasure(
        &self,
        start: i64,
        end: i64,
        sources: usize,
        clips: usize,
        allow_text_expansion: bool,
    ) -> StoreResult<ErasureReport> {
        self.update_erasure(|tx| {
            // The recording guard excludes additions, other erasers and staged
            // cleanup. Only reclaim can shrink the set of retained boundaries.
            let retained: i64 = tx.query_row(
                "SELECT count(*) FROM segments WHERE audio AND staged=0 AND start_ms<?2 AND end_ms>?1
                 AND (start_ms<?1 OR end_ms>?2)",
                params![start, end],
                |r| r.get(0),
            )?;
            if usize::try_from(retained).ok() != Some(sources) {
                return Err(Invalid("archive boundary changed"));
            }
            let mut report = ErasureReport::default();
            let mut after = 0;
            loop {
                let batch = boundaries(tx, start, end, after, false)?;
                if batch.is_empty() {
                    break;
                }
                for source in batch {
                    after = source.seq;
                    text::preserve(tx, &source, start, end, &mut report)?;
                }
            }
            // Check inside the publication transaction so refusal rolls back
            // retained sides and anomaly records on every track together.
            if !allow_text_expansion && (report.indivisible_segments != 0 || report.crossing_spans != 0) {
                return Err(super::ArchiveError::TextExpansionRequired {
                    indivisible_segments: report.indivisible_segments,
                    crossing_spans: report.crossing_spans,
                });
            }
            report.affected_segments = tx.execute(
                "DELETE FROM segments WHERE staged=0 AND start_ms<?2 AND end_ms>?1",
                params![start, end],
            )? as u64;
            let published = tx.execute(
                "UPDATE segments SET staged=0 WHERE staged=1 AND audio AND end_ms IS NOT NULL",
                [],
            )?;
            if published != clips {
                return Err(Invalid("missing staged clip"));
            }
            split_gaps(tx, start, end)?;
            Ok(report)
        })
    }
}

fn boundaries(
    db: &Connection,
    start: i64,
    end: i64,
    after: i64,
    audio: bool,
) -> StoreResult<Vec<Boundary>> {
    let mut stmt = db.prepare(
        "SELECT id,session,track,start_ms,end_ms,offset_minutes,seq FROM segments
         WHERE staged=0 AND start_ms<?2 AND end_ms>?1 AND (start_ms<?1 OR end_ms>?2)
         AND seq>?3 AND audio=?4 ORDER BY seq LIMIT 32",
    )?;
    let mut rows = stmt.query(params![start, end, after, audio])?;
    let mut sources = Vec::new();
    while let Some(row) = rows.next()? {
        let track = match row.get::<_, String>(2)?.as_str() {
            "mic" => Track::Mic,
            "system" => Track::System,
            _ => return Err(Invalid("archive track")),
        };
        sources.push(Boundary {
            id: row.get(0)?,
            session: row.get(1)?,
            track,
            start: row.get(3)?,
            end: row.get(4)?,
            offset: row.get(5)?,
            seq: row.get(6)?,
        });
    }
    Ok(sources)
}

fn sample_index(ms: i64) -> StoreResult<usize> {
    usize::try_from(ms)
        .ok()
        .and_then(|n| n.checked_mul(16))
        .ok_or(Invalid("clip time"))
}

fn split_gaps(tx: &Connection, start: i64, end: i64) -> StoreResult<()> {
    // The new pieces only touch the window and so cannot match the DELETE.
    tx.execute(
        "INSERT OR IGNORE INTO gaps(session,track,start_ms,end_ms,kind)
                SELECT session,track,start_ms,?1,kind FROM gaps WHERE start_ms<?1 AND end_ms>?1",
        [start],
    )?;
    tx.execute(
        "INSERT OR IGNORE INTO gaps(session,track,start_ms,end_ms,kind)
                SELECT session,track,?1,end_ms,kind FROM gaps WHERE start_ms<?1 AND end_ms>?1",
        [end],
    )?;
    tx.execute(
        "DELETE FROM gaps WHERE start_ms<?2 AND end_ms>?1",
        params![start, end],
    )?;
    Ok(())
}
