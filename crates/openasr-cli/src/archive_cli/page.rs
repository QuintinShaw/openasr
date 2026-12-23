use super::{Archive, Query, Track, parse_track};
use anyhow::{Result, ensure};
use clap::Args;
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const LIMIT: u32 = 100;
pub(super) const MAX_CHARS: u32 = 65_536;
pub(super) const MAX_MINUTES: u32 = 31 * 24 * 60;

#[derive(Debug, Default, Args, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Filters {
    #[arg(long)]
    start_ms: Option<i64>,
    #[arg(long)]
    end_ms: Option<i64>,
    #[arg(long, conflicts_with_all=["start_ms","end_ms"])]
    last_minutes: Option<u32>,
    #[arg(long)]
    speaker: Option<String>,
    #[arg(long, value_parser=parse_track)]
    track: Option<Track>,
    #[arg(long)]
    pub(super) id: Option<String>,
    #[arg(long)]
    limit: Option<u32>,
    #[arg(long)]
    offset: Option<u32>,
    /// Total transcript characters per page (default 8192).
    #[arg(long)]
    max_chars: Option<u32>,
    #[arg(skip)]
    pub(super) keyword: Option<String>,
    #[arg(skip)]
    pub(super) context: Option<u32>,
}

pub(super) fn now_ms() -> Result<i64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_millis()
        .try_into()?)
}

pub(super) fn recent_window(minutes: u32, end: i64) -> Result<(i64, i64)> {
    ensure!(
        (1..=MAX_MINUTES).contains(&minutes),
        "last-minutes must be 1..={MAX_MINUTES}"
    );
    Ok((
        (end.saturating_sub(i64::from(minutes) * 60_000)).max(0),
        end,
    ))
}

impl Filters {
    pub(super) fn read(
        self,
        archive: &Archive,
        keywords: Vec<String>,
        session: Option<String>,
    ) -> Result<Value> {
        let (start_ms, end_ms) = if let Some(minutes) = self.last_minutes {
            ensure!(
                self.start_ms.is_none() && self.end_ms.is_none(),
                "conflicting windows"
            );
            let (start, end) = recent_window(minutes, now_ms()?)?;
            (Some(start), Some(end))
        } else {
            (self.start_ms, self.end_ms)
        };
        let limit = self.limit.unwrap_or_else(|| {
            self.context
                .map_or(20, |n| n.saturating_mul(2).saturating_add(1))
        });
        let offset = self.offset.unwrap_or_default();
        let mut remaining = self.max_chars.unwrap_or(8192);
        ensure!((1..=LIMIT).contains(&limit), "limit must be 1..={LIMIT}");
        ensure!(
            (1..=MAX_CHARS).contains(&remaining),
            "max-chars must be 1..={MAX_CHARS}"
        );
        ensure!(offset.checked_add(limit).is_some(), "offset too large");
        let query = Query {
            start_ms,
            end_ms,
            keyword: self.keyword,
            keywords,
            context: self.context,
            session,
            speaker: self.speaker,
            track: self.track,
            id: self.id,
            limit: Some(limit + 1),
            offset: Some(offset),
        };
        let mut entries = archive.query(&query)?;
        let count = entries.len();
        let mut taken = 0;
        let mut truncated = false;
        for (index, entry) in entries.iter_mut().take(limit as usize).enumerate() {
            if remaining == 0 {
                break;
            }
            if let Some(text) = &mut entry.text {
                let chars = text.chars().count() as u32;
                if chars > remaining {
                    // Move intact entries to the next page. Only excerpt an oversized first row.
                    if index != 0 {
                        break;
                    }
                    *text = excerpt(
                        text,
                        query.keyword.as_deref().or_else(|| {
                            query
                                .keywords
                                .iter()
                                .find(|word| {
                                    text.to_ascii_lowercase()
                                        .contains(&word.to_ascii_lowercase())
                                })
                                .map(String::as_str)
                        }),
                        remaining as usize,
                    );
                    truncated = true;
                }
                remaining = remaining.saturating_sub(chars);
            }
            taken = index + 1;
        }
        entries.truncate(taken);
        let next_offset = (taken < count).then_some(offset + taken as u32);
        let status = if entries.iter().any(|e| e.text.is_some()) {
            "matched"
        } else if !entries.is_empty() || archive.has_pending(&query)? {
            "pending"
        } else {
            "no_match"
        };
        Ok(
            json!({"status":status,"entries":entries,"next_offset":next_offset,"truncated":truncated}),
        )
    }
}

fn excerpt(text: &str, keyword: Option<&str>, budget: usize) -> String {
    let start = keyword
        .and_then(|word| {
            let hit = text
                .find(word)
                .or_else(|| text.to_ascii_lowercase().find(&word.to_ascii_lowercase()))?;
            let padding = budget.saturating_sub(word.chars().count()) / 2;
            Some(text[..hit].chars().count().saturating_sub(padding))
        })
        .unwrap_or_default();
    text.chars().skip(start).take(budget).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn archive_window_and_unicode_excerpt_are_bounded() {
        assert!(recent_window(0, 900_000).is_err());
        assert!(recent_window(u32::MAX, 900_000).is_err());
        assert_eq!(recent_window(5, 900_000).unwrap(), (600_000, 900_000));
        assert_eq!(
            excerpt("记录Meeting会议", Some("meeting"), 9),
            "录Meeting会"
        );
        assert_eq!(excerpt("记录Meeting会议", Some("会议"), 2), "会议");
    }
}
