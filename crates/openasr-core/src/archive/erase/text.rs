use super::{Boundary, Connection, ErasureReport, Invalid, StoreResult, params, window};
use crate::archive::timed::{self, TextSpan};

pub(super) fn preserve(
    db: &Connection,
    source: &Boundary,
    start: i64,
    end: i64,
    report: &mut ErasureReport,
) -> StoreResult<()> {
    window(source.start, source.end)?;
    let text: Option<String> =
        db.query_row("SELECT text FROM segments WHERE id=?", [&source.id], |r| {
            r.get(0)
        })?;
    let Some(text) = text else {
        return Ok(());
    };
    let mut stmt = db.prepare(
        "SELECT start_ms,end_ms,text FROM text_spans WHERE segment_id=? ORDER BY start_ms",
    )?;
    let mut rows = stmt.query([&source.id])?;
    let mut units = Vec::new();
    let mut remaining = text.len();
    while let Some(row) = rows.next()? {
        let unit = TextSpan {
            start_ms: row.get(0)?,
            end_ms: row.get(1)?,
            text: row.get(2)?,
        };
        remaining = remaining
            .checked_sub(unit.text.len().max(1))
            .ok_or(Invalid("transcript timing size"))?;
        units.push(unit);
    }
    if units.is_empty() {
        report.indivisible_segments += 1;
        db.execute(
            "INSERT OR IGNORE INTO anomalies(id,kind) VALUES(?,'erased_indivisible_text')",
            [&source.id],
        )?;
        return Ok(());
    }
    timed::validate(&text, source.end - source.start, &units)?;
    let left = units.partition_point(|s| source.start + s.end_ms <= start);
    let right = units.partition_point(|s| source.start + s.start_ms < end);
    let crossing = units[left..right]
        .iter()
        .filter(|s| source.start + s.start_ms < start || source.start + s.end_ms > end)
        .count();
    if crossing > 0 {
        report.crossing_spans += crossing as u64;
        db.execute(
            "INSERT OR IGNORE INTO anomalies(id,kind) VALUES(?,'erased_crossing_span')",
            [&source.id],
        )?;
    }
    retain_side(db, source, &mut units[..left])?;
    retain_side(db, source, &mut units[right..])
}

fn retain_side(db: &Connection, source: &Boundary, units: &mut [TextSpan]) -> StoreResult<()> {
    let (Some(first), Some(last)) = (units.first(), units.last()) else {
        return Ok(());
    };
    let base = first.start_ms;
    let start = source.start + base;
    let end = source.start + last.end_ms;
    let mut text = String::new();
    for unit in units.iter_mut() {
        text.push_str(&unit.text);
        unit.start_ms -= base;
        unit.end_ms -= base;
    }
    // New ids fence stale leases. Inherit verification rather than restarting
    // retention clocks, and use the normal text trigger for FTS and Markdown.
    let id: String = db.query_row(
        "INSERT INTO segments(id,session,track,start_ms,end_ms,offset_minutes,day,speaker,audio)
         SELECT lower(hex(randomblob(16))),session,track,?1,?2,offset_minutes,
                date(?1/1000+offset_minutes*60,'unixepoch'),speaker,0
         FROM segments WHERE id=?3 RETURNING id",
        params![start, end, source.id],
        |r| r.get(0),
    )?;
    let copied = db.execute(
        "INSERT INTO jobs(segment_id,state,last_progress_ms,verified_ms)
         SELECT ?1,state,last_progress_ms,verified_ms FROM jobs
         WHERE segment_id=?2 AND state='committed'",
        params![id, source.id],
    )?;
    if copied != 1 || db.execute("UPDATE segments SET text=? WHERE id=?", params![text, id])? != 1 {
        return Err(Invalid("text boundary publication"));
    }
    timed::save_spans(db, &id, units)
}
