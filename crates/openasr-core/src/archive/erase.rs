//! Stop and drain both inputs and invalidate frame taps before erasing. The
//! exclusive recording lock spans crash recovery, clipping and publication.
use super::{
    Archive, Connection, Invalid, StoreResult, Track, check_id, codec, decode_clip, params, window,
};

#[cfg(test)]
mod tests;

struct Boundary {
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
        self.update(|tx| {
            if tx.execute(
                "DELETE FROM segments WHERE id=? AND staged=0 AND end_ms IS NOT NULL",
                [id],
            )? != 1
            {
                return Err(Invalid("unknown segment"));
            }
            Ok(())
        })
    }

    /// Erase [start_ms, end_ms) on both tracks. Returns the number of original
    /// segments affected. Surviving audio is queued for fresh transcription:
    /// segment-level text cannot be sliced safely. If a boundary has already
    /// lost its audio, reject the entire window rather than guess word times.
    pub fn delete_window(&self, start_ms: i64, end_ms: i64) -> StoreResult<u64> {
        window(start_ms, end_ms)?;
        let _guard = self.deletion_guard()?;
        self.reconcile_for_erase()?;
        self.ensure_reconciled()?;
        let boundaries = self.boundaries(start_ms, end_ms)?;
        let mut clips = Vec::new();
        let result = (|| {
            for source in &boundaries {
                self.clip_boundary(source, start_ms, end_ms, &mut clips)?;
            }
            self.publish_erasure(start_ms, end_ms, &boundaries, &clips)
        })();
        if result.is_err() {
            // A failed encode can leave even an unfinished staged file. Never
            // remove a published clip if only post-commit replay failed.
            self.reconcile_for_erase()?;
        }
        result
    }

    fn boundaries(&self, start: i64, end: i64) -> StoreResult<Vec<Boundary>> {
        let db = self.connect(false)?;
        let mut stmt = db.prepare(
            "SELECT id,session,track,start_ms,end_ms,offset_minutes,audio FROM segments
             WHERE staged=0 AND start_ms<?2 AND end_ms>?1 AND (start_ms<?1 OR end_ms>?2)",
        )?;
        let mut rows = stmt.query(params![start, end])?;
        let mut sources = Vec::new();
        while let Some(row) = rows.next()? {
            if !row.get::<_, bool>(6)? {
                return Err(Invalid("partial erasure requires retained audio"));
            }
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
            });
        }
        Ok(sources)
    }

    fn clip_boundary(
        &self,
        source: &Boundary,
        start: i64,
        end: i64,
        clips: &mut Vec<String>,
    ) -> StoreResult<()> {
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
            clips.push(stage(
                source.start,
                start,
                pcm.get(..cut).ok_or(Invalid("clip prefix"))?,
            )?);
        }
        if source.end > end {
            let cut = sample_index(end - source.start)?;
            clips.push(stage(
                end,
                source.end,
                pcm.get(cut..).ok_or(Invalid("clip suffix"))?,
            )?);
        }
        Ok(())
    }

    fn publish_erasure(
        &self,
        start: i64,
        end: i64,
        sources: &[Boundary],
        clips: &[String],
    ) -> StoreResult<u64> {
        self.update(|tx| {
            // A concurrent commit is intentionally discarded by DELETE. A
            // concurrent reclaim must not be undone by publishing its clips.
            for source in sources {
                let retained: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM segments WHERE id=? AND audio AND staged=0)",
                    [&source.id],
                    |row| row.get(0),
                )?;
                if !retained {
                    return Err(Invalid("archive boundary changed"));
                }
            }
            let removed = tx.execute(
                "DELETE FROM segments WHERE staged=0 AND start_ms<?2 AND end_ms>?1",
                params![start, end],
            )?;
            for id in clips {
                if tx.execute(
                    "UPDATE segments SET staged=0
                     WHERE id=? AND staged=1 AND audio AND end_ms IS NOT NULL",
                    [id],
                )? != 1
                {
                    return Err(Invalid("missing staged clip"));
                }
            }
            split_gaps(tx, start, end)?;
            Ok(removed as u64)
        })
    }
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
