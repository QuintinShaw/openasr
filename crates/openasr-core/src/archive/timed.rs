//! ASR-provided timing only. Never infer alignment from character counts.
use super::{Archive, Connection, Invalid, Lease, StoreResult, params, window};
use serde::{Deserialize, Serialize};

/// One indivisible ASR unit, in milliseconds relative to the segment start.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TextSpan {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

impl Archive {
    /// Units must be ordered and non-overlapping. Only boundary whitespace may
    /// differ from `text`; stored units reproduce the exact original transcript.
    pub fn commit_timed(
        &self,
        lease: &Lease,
        now_ms: i64,
        text: &str,
        speaker: Option<&str>,
        spans: &[TextSpan],
    ) -> StoreResult<()> {
        if spans.is_empty() {
            return Err(Invalid("missing transcript timing"));
        }
        self.commit_with_spans(lease, now_ms, text, speaker, spans)
    }
}

// Native segment joins trim edges and may insert separators. Match only at
// the current cursor, never searching ahead or normalizing interior text.
fn aligned_units<'a>(
    text: &'a str,
    duration: i64,
    spans: &[TextSpan],
) -> StoreResult<Vec<&'a str>> {
    let mut rest = text;
    let mut previous = 0;
    let mut units = Vec::new();
    for (index, span) in spans.iter().enumerate() {
        let content = span.text.trim();
        if span.start_ms < previous
            || span.end_ms <= span.start_ms
            || span.end_ms > duration
            || content.is_empty()
        {
            return Err(Invalid("transcript timing"));
        }
        previous = span.end_ms;
        let mut tail = rest
            .trim_start()
            .strip_prefix(content)
            .ok_or(Invalid("transcript alignment"))?;
        if index + 1 == spans.len() {
            tail = tail.trim_start();
        }
        // Attach each separator to the following unit, preserving the exact
        // UTF-8 bytes even for tabs, newlines or mixed CJK/English speech.
        units.push(&rest[..rest.len() - tail.len()]);
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(Invalid("incomplete transcript alignment"));
    }
    Ok(units)
}

pub(super) fn validate(text: &str, duration: i64, spans: &[TextSpan]) -> StoreResult<()> {
    aligned_units(text, duration, spans)?;
    if !spans.iter().flat_map(|s| s.text.bytes()).eq(text.bytes()) {
        return Err(Invalid("stored transcript alignment"));
    }
    Ok(())
}

pub(super) fn save_spans(db: &Connection, id: &str, spans: &[TextSpan]) -> StoreResult<()> {
    if spans.is_empty() {
        return Ok(());
    }
    // Lease.entry is caller-visible; only the authoritative row bounds the units.
    let (start, end, text): (i64, i64, String) = db.query_row(
        "SELECT start_ms,end_ms,text FROM segments WHERE id=?",
        [id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    window(start, end)?;
    let units = aligned_units(&text, end - start, spans)?;
    let mut insert =
        db.prepare("INSERT INTO text_spans(segment_id,start_ms,end_ms,text) VALUES(?,?,?,?)")?;
    for (span, original) in spans.iter().zip(units) {
        if insert.execute(params![id, span.start_ms, span.end_ms, original])? != 1 {
            return Err(Invalid("transcript timing write"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_joins_and_boundary_whitespace_preserve_original_bytes() {
        let pieces = [" hello ", "world", "中文", "Next  sentence."];
        let spans: Vec<_> = pieces
            .iter()
            .enumerate()
            .map(|(i, text)| TextSpan {
                start_ms: i as i64 * 100,
                end_ms: (i as i64 + 1) * 100,
                text: (*text).into(),
            })
            .collect();
        let native = crate::transcript_text::join_segment_texts(pieces);
        assert_eq!(native, "hello world中文Next  sentence.");
        for original in [
            native.as_str(),
            "\thello\r\nworld 中文\u{3000}Next  sentence.  ",
        ] {
            assert_eq!(
                aligned_units(original, 400, &spans).unwrap().concat(),
                original
            );
        }
        for mismatch in [
            "Hello world中文Next  sentence.",
            "hello, world中文Next  sentence.",
            "hello world中文Next sentence.",
            "hello world中文Next  sentence. extra",
        ] {
            assert!(aligned_units(mismatch, 400, &spans).is_err());
        }
    }
}
