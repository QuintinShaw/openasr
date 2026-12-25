use crate::native_segment_cli::{resolve_model_source_for_backend, transcribe_with_backend};
use anyhow::{Result, bail, ensure};
use clap::{Args, Subcommand};
use openasr_core::{
    BackendKind, NativeExecutionServices, OpenAsrConfig, RequestSource, Transcription,
    TranscriptionRequest,
    archive::{Archive, Query, Recorder, RecordingOptions, TextSpan, Track},
};
use std::{
    fs::File,
    io::{self, Read, Write},
    path::PathBuf,
    sync::Arc,
};

mod page;
use page::{Filters, now_ms, recent_window};

#[derive(Debug, Args)]
pub(crate) struct Options {
    /// Dedicated local archive directory.
    #[arg(long)]
    root: PathBuf,
    #[command(subcommand)]
    action: Action,
}

#[derive(Debug, Subcommand)]
enum Action {
    /// Ingest mono 16 kHz signed little-endian PCM (stdin unless --input is set).
    Record {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        session: String,
        #[arg(long, value_parser=parse_track)]
        track: Track,
        /// Unix milliseconds of the first sample.
        #[arg(long)]
        start_ms: i64,
        #[arg(long, default_value_t = 0, allow_negative_numbers = true)]
        offset_minutes: i32,
        /// Opus bitrate; 12 kbps is experimental.
        #[arg(long, default_value_t = 20)]
        bitrate_kbps: u32,
        #[arg(long)]
        continuous: bool,
        #[arg(long)]
        dtx: bool,
        #[arg(long, default_value_t = 120)]
        slice_seconds: u32,
        #[arg(long, default_value_t = 1500)]
        padding_ms: u32,
    },
    /// Attempt one pending batch using an installed model or local .oasr pack. Never pulls.
    Transcribe {
        #[arg(
            long,
            required_unless_present = "model_pack",
            conflicts_with = "model_pack"
        )]
        model: Option<String>,
        #[arg(long)]
        model_pack: Option<PathBuf>,
        #[arg(long, default_value_t = 50, value_parser=clap::value_parser!(u32).range(1..=1000))]
        limit: u32,
    },
    /// Print matching segments as JSON.
    Timeline(Filters),
    /// Search transcript text.
    Search {
        #[arg(required=true, num_args=1..=32)]
        keyword: Vec<String>,
        #[command(flatten)]
        filters: Filters,
    },
    /// Read one session across tracks or one segment by --id.
    Session {
        #[arg(required_unless_present = "id", conflicts_with = "id")]
        session: Option<String>,
        /// Adjacent segments on each side within the same session.
        #[arg(long, requires="id", conflicts_with="session", value_parser=clap::value_parser!(u32).range(0..=49))]
        context: Option<u32>,
        #[command(flatten)]
        filters: Filters,
    },
    /// Show durable queue statistics.
    Backlog,
    /// Report whether any daily Markdown projections are out of date.
    MarkdownStatus,
    /// Retry rebuilding daily Markdown from the authoritative database.
    RebuildMarkdown,
    /// Explicitly discard an unresolved recording or orphan, not published audio.
    DiscardUnresolved { id: String },
    /// List terminally failed segment IDs in publication order.
    Failed {
        #[arg(long, default_value_t = 0)]
        offset: u32,
        #[arg(long, default_value_t = 20, value_parser=clap::value_parser!(u32).range(1..=100))]
        limit: u32,
    },
    /// Requeue a failed segment.
    Retry { id: String },
    /// Pause both tracks first. Permanently erase one segment or a sample window.
    #[command(group(clap::ArgGroup::new("target").args(["id","start_ms","last_minutes"]).required(true)))]
    Delete {
        /// Permit removing whole crossing text units when the original audio is gone.
        #[arg(long, conflicts_with = "id")]
        allow_text_expansion: bool,
        #[arg(long)]
        id: Option<String>,
        #[arg(long, requires = "end_ms")]
        start_ms: Option<i64>,
        #[arg(long, requires = "start_ms")]
        end_ms: Option<i64>,
        #[arg(long)]
        last_minutes: Option<u32>,
    },
    /// Remove completed audio while retaining the transcript.
    Reclaim { id: String },
}

fn parse_track(s: &str) -> Result<Track, &'static str> {
    match s {
        "mic" => Ok(Track::Mic),
        "system" => Ok(Track::System),
        _ => Err("expected mic or system"),
    }
}

pub(crate) fn run(Options { root, action }: Options) -> Result<()> {
    let archive = match &action {
        Action::Backlog
        | Action::MarkdownStatus
        | Action::Failed { .. }
        | Action::Timeline(_)
        | Action::Search { .. }
        | Action::Session { .. } => Archive::open_read_only(&root)?,
        _ => Archive::open(&root)?,
    };
    let page = match action {
        Action::Record {
            input,
            session,
            track,
            start_ms,
            offset_minutes,
            bitrate_kbps,
            continuous,
            dtx,
            slice_seconds,
            padding_ms,
        } => {
            let reader: Box<dyn Read> = match input {
                Some(p) => Box::new(File::open(p)?),
                None => Box::new(io::stdin().lock()),
            };
            return record(
                reader,
                Recorder::new(
                    archive,
                    RecordingOptions {
                        session,
                        track,
                        start_ms,
                        offset_minutes,
                        bitrate_kbps,
                        continuous,
                        dtx,
                        slice_seconds,
                        padding_ms,
                    },
                )?,
            );
        }
        Action::Transcribe {
            model,
            model_pack,
            limit,
        } => {
            ensure!(
                model.as_ref().is_none_or(|s| !s.trim().is_empty()),
                "empty model"
            );
            let source = resolve_model_source_for_backend(
                "archive transcribe",
                model.as_deref(),
                BackendKind::Native,
                model_pack.as_deref(),
                &OpenAsrConfig::default(),
                true,
            )?;
            let services = Arc::new(NativeExecutionServices::for_local_process()?);
            return drain(&archive, limit, |pcm| {
                let samples = pcm.into_iter().map(|s| f32::from(s) / 32768.0).collect();
                let request = TranscriptionRequest::new("archive.wav", &source.model_id)
                    .with_model_pack_path(source.model_pack_path.clone())
                    .with_source(RequestSource::CliTranscribe)
                    .with_prepared_samples(Some(Arc::new(samples)));
                transcribe_with_backend(&services, BackendKind::Native, request)
            });
        }
        Action::Timeline(f) => f.read(&archive, vec![], None)?,
        Action::Search { keyword, filters } => filters.read(&archive, keyword, None)?,
        Action::Session {
            session,
            context,
            mut filters,
        } => {
            filters.context = context;
            filters.read(&archive, vec![], session)?
        }
        Action::MarkdownStatus => {
            serde_json::json!({"markdown_pending": archive.markdown_pending()?})
        }
        Action::RebuildMarkdown => return archive.rebuild_markdown().map_err(Into::into),
        Action::DiscardUnresolved { id } => {
            return archive.discard_unresolved_audio(&id).map_err(Into::into);
        }
        Action::Backlog => serde_json::to_value(archive.backlog()?)?,
        Action::Failed { offset, limit } => {
            serde_json::to_value(archive.failed_ids(offset, limit)?)?
        }
        Action::Retry { id } => return archive.retry_failed(&id).map_err(Into::into),
        Action::Delete {
            allow_text_expansion,
            last_minutes,
            id,
            start_ms,
            end_ms,
        } => {
            let (start, end) = match (id, start_ms, end_ms, last_minutes) {
                (None, None, None, Some(minutes)) => recent_window(minutes, now_ms()?)?,
                (Some(id), None, None, None) => {
                    return archive.delete_segment(&id).map_err(Into::into);
                }
                (None, Some(start), Some(end), None) => (start, end),
                _ => bail!("expected --id or both window bounds"),
            };
            let report = if allow_text_expansion {
                archive.delete_window_allow_text_expansion(start, end)?
            } else {
                archive.delete_window_report(start, end)?
            };
            serde_json::to_value(report)?
        }
        Action::Reclaim { id } => return archive.reclaim(&id).map_err(Into::into),
    };
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &page)?;
    writeln!(out)?;
    Ok(())
}

fn record(mut input: impl Read, mut recorder: Recorder) -> Result<()> {
    let mut bytes = [0u8; 8192];
    let mut carry = 0;
    let mut samples = Vec::with_capacity(bytes.len() / 2);
    loop {
        let n = match input.read(&mut bytes[carry..]) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if n == 0 {
            ensure!(carry == 0, "truncated PCM sample");
            break;
        }
        let len = n + carry;
        samples.clear();
        samples.extend(
            bytes[..len]
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes),
        );
        if !samples.is_empty() {
            recorder.push(&samples)?;
        }
        carry = len % 2;
        if carry != 0 {
            bytes[0] = bytes[len - 1];
        }
    }
    recorder.finish().map_err(Into::into)
}

fn text_spans(segments: Vec<openasr_core::Segment>) -> Result<Vec<TextSpan>> {
    segments
        .into_iter()
        // Native transcript assembly omits empty pieces; they carry no text
        // to associate with a timestamp.
        .filter(|segment| !segment.text.trim().is_empty())
        .map(|segment| {
            ensure!(
                segment.start.is_finite()
                    && segment.start >= 0.0
                    && segment.end.is_finite()
                    && segment.end > segment.start,
                "invalid ASR segment timing"
            );
            Ok(TextSpan {
                start_ms: (f64::from(segment.start) * 1000.0).round() as i64,
                end_ms: (f64::from(segment.end) * 1000.0).round() as i64,
                text: segment.text,
            })
        })
        .collect()
}

// Keep inference outside the store transaction. A racing deletion or another
// worker's completion must still pass the store's conditional commit.
fn drain(
    archive: &Archive,
    limit: u32,
    mut infer: impl FnMut(Vec<i16>) -> Result<Transcription>,
) -> Result<()> {
    drain_at(archive, limit, &mut infer, now_ms)
}

fn drain_at(
    archive: &Archive,
    limit: u32,
    mut infer: impl FnMut(Vec<i16>) -> Result<Transcription>,
    clock: impl Fn() -> Result<i64>,
) -> Result<()> {
    let mut failed = 0;
    for _ in 0..limit {
        let Some(lease) = archive.claim(clock()?, 15 * 60_000)? else {
            break;
        };
        let mut attempt = || -> Result<()> {
            let result = infer(archive.lease_samples(&lease, clock()?)?)?;
            ensure!(!result.is_truncated(), "incomplete archive transcription");
            let spans = text_spans(result.segments)?;
            archive
                .commit_timed(&lease, clock()?, &result.text, None, &spans)
                .map_err(Into::into)
        };
        if attempt().is_err() {
            archive.fail_if_current(&lease, clock()?)?;
            failed += 1;
        }
    }
    ensure!(
        failed == 0,
        "{failed} archive segment(s) failed; check archive backlog before retrying"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use serde_json::{Value, json};

    fn transcript(text: &str) -> Transcription {
        Transcription {
            text: text.into(),
            segments: vec![openasr_core::Segment {
                start: 0.125,
                end: 0.875,
                text: text.into(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: vec![],
            }],
            ..Default::default()
        }
    }

    #[test]
    fn asr_spans_keep_clip_relative_milliseconds() -> Result<()> {
        let mut result = transcript("real timing");
        let spans = text_spans(result.segments.clone())?;
        assert_eq!((spans[0].start_ms, spans[0].end_ms), (125, 875));
        assert_eq!(spans[0].text, result.text);
        result.segments[0].start = f32::NAN;
        assert!(text_spans(result.segments).is_err());
        Ok(())
    }

    #[test]
    fn drain_preserves_english_segment_separators_and_exact_window_boundaries() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let archive = Archive::open(dir.path())?;
        let recorder = Recorder::new(
            archive.clone(),
            RecordingOptions {
                start_ms: 1000,
                continuous: true,
                ..Default::default()
            },
        )?;
        record(&[0u8; 32000][..], recorder)?;
        let mut result = transcript("hello world. Next sentence.");
        let template = result.segments[0].clone();
        result.segments = [
            (0.0, 0.25, "hello"),
            (0.25, 0.25, " "),
            (0.25, 0.5, "world."),
            (0.5, 1.0, " Next sentence. "),
        ]
        .into_iter()
        .map(|(start, end, text)| openasr_core::Segment {
            start,
            end,
            text: text.into(),
            ..template.clone()
        })
        .collect();
        let mut result = Some(result);
        drain(&archive, 1, |_| Ok(result.take().unwrap()))?;
        let entry = archive.query(&Query::default())?.remove(0);
        assert_eq!(entry.text.as_deref(), Some("hello world. Next sentence."));
        archive.reclaim(&entry.id)?;
        archive.delete_window(1500, 2000)?;
        let remaining = Archive::open(dir.path())?.query(&Query::default())?;
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].text.as_deref(), Some("hello world."));
        Ok(())
    }

    #[test]
    fn drain_continues_after_deletion_or_expiry_during_inference() -> Result<()> {
        for delete in [true, false] {
            let dir = tempfile::tempdir()?;
            let archive = Archive::open(dir.path())?;
            for start_ms in [1000, 2000] {
                let recorder = Recorder::new(
                    archive.clone(),
                    RecordingOptions {
                        session: "demo".into(),
                        track: Track::Mic,
                        start_ms,
                        continuous: true,
                        ..Default::default()
                    },
                )?;
                record(&[0u8; 32000][..], recorder)?;
            }
            let first = archive.pending(2)?[0].id.clone();
            let now = std::cell::Cell::new(3000);
            let mut calls = 0;
            let result = drain_at(
                &archive,
                2,
                |_| {
                    calls += 1;
                    if calls == 1 {
                        if delete {
                            archive.delete_segment(&first)?;
                        } else {
                            now.set(now.get() + 15 * 60_000);
                        }
                        return Ok(transcript("stale"));
                    }
                    Ok(transcript("next"))
                },
                || Ok(now.get()),
            );
            assert!(result.is_err());
            assert_eq!(calls, 2);
            let stats = archive.backlog()?;
            assert_eq!(stats.committed, 1);
            assert_eq!(
                (stats.deleted, stats.retry),
                if delete { (1, 0) } else { (0, 1) }
            );
            assert!(
                archive
                    .query(&Query::default())?
                    .iter()
                    .all(|e| e.text.as_deref() != Some("stale"))
            );
        }
        Ok(())
    }

    #[derive(Parser)]
    struct LocalParser {
        #[command(flatten)]
        _options: Options,
    }

    #[test]
    fn window_text_expansion_requires_a_separate_flag() {
        for allowed in [false, true] {
            let mut args = vec![
                "archive",
                "--root",
                "archive",
                "delete",
                "--last-minutes",
                "5",
            ];
            if allowed {
                args.push("--allow-text-expansion");
            }
            let parsed = LocalParser::try_parse_from(args).unwrap();
            assert!(
                matches!(parsed._options.action, Action::Delete { allow_text_expansion, .. } if allow_text_expansion == allowed)
            );
        }
    }

    #[test]
    fn archive_requires_explicit_source_and_complete_deletion_window() {
        for args in [
            vec!["failed", "--offset", "20", "--limit", "10"],
            vec!["session", "--id", "abc", "--context", "2"],
            vec!["search", "会议", "meeting", "--limit", "2"],
        ] {
            LocalParser::try_parse_from(["archive", "--root", "archive"].into_iter().chain(args))
                .unwrap();
        }
        for args in [
            vec!["failed", "--limit", "101"],
            vec!["session"],
            vec!["search"],
            vec!["session", "demo", "--context", "2"],
            vec!["session", "--id", "abc", "--context", "50"],
            vec!["session", "demo", "--id", "abc"],
            vec!["delete", "--last-minutes", "5", "--id", "abc"],
            vec!["delete", "--id", "abc", "--allow-text-expansion"],
            vec!["transcribe"],
            vec!["transcribe", "--model", "a", "--model-pack", "b.oasr"],
            vec!["delete", "--start-ms", "1"],
            vec!["delete", "--id", "abc", "--end-ms", "10", "--start-ms", "1"],
        ] {
            assert!(
                LocalParser::try_parse_from(
                    ["archive", "--root", "archive"]
                        .into_iter()
                        .chain(args.iter().copied())
                )
                .is_err(),
                "{args:?}"
            );
        }
        assert!(
            LocalParser::try_parse_from([
                "archive",
                "--root",
                "archive",
                "transcribe",
                "--model",
                "whisper-small"
            ])
            .is_ok()
        );
    }

    #[test]
    fn archive_readers_never_create_a_root() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("absent");
        for action in [
            Action::Backlog,
            Action::MarkdownStatus,
            Action::Failed {
                offset: 0,
                limit: 20,
            },
            Action::Timeline(Filters::default()),
        ] {
            assert!(
                run(Options {
                    root: root.clone(),
                    action
                })
                .is_err()
            );
            assert!(!root.exists());
        }
        Ok(())
    }

    #[test]
    fn archive_pages_preserve_ids_and_bound_text() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("archive");
        let archive = Archive::open(&root)?;
        for track in [Track::Mic, Track::System] {
            let recorder = Recorder::new(
                archive.clone(),
                RecordingOptions {
                    session: "demo".into(),
                    track,
                    start_ms: 1_700_000_000_000,
                    continuous: true,
                    ..Default::default()
                },
            )?;
            record(&[0u8; 32000][..], recorder)?;
        }
        drain(&archive, 2, |_| Ok(transcript("demo会议")))?;
        let reader = Archive::open_read_only(&root)?;
        let read =
            |args: Value| serde_json::from_value::<Filters>(args)?.read(&reader, vec![], None);
        let first = read(json!({"keyword":"会议","max_chars":2}))?;
        assert_eq!(first["entries"][0]["text"], "会议");
        assert_eq!(first["truncated"], true);
        assert_eq!(first["next_offset"], 1);
        let second = read(json!({"offset":1,"limit":1}))?;
        assert!(second["next_offset"].is_null());
        assert_ne!(second["entries"][0]["id"], first["entries"][0]["id"]);
        for bad in [
            json!({"path":"../other"}),
            json!({"id":"../../other"}),
            json!({"max_chars":0}),
            json!({"limit":101}),
            json!({"offset":u32::MAX}),
            json!({"last_minutes":5,"start_ms":0}),
        ] {
            assert!(read(bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn archive_retry_preserves_audio_and_read_only_reader_sees_new_commits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("archive");
        let archive = Archive::open(&root)?;
        let reader = Archive::open_read_only(&root)?;
        let recorder = Recorder::new(
            archive.clone(),
            RecordingOptions {
                session: "demo".into(),
                track: Track::Mic,
                start_ms: 1_700_000_000_000,
                continuous: true,
                ..Default::default()
            },
        )?;
        let pcm = [0x11, 0x20, 0x11, 0xe0].repeat(8000);
        record((&pcm[..1]).chain(&pcm[1..]), recorder)?;
        let now = now_ms()?;
        assert!(drain_at(&archive, 1, |_| bail!("private failure"), || Ok(now)).is_err());
        let pending = Filters::default().read(&reader, vec!["meeting".into()], None)?;
        assert_eq!(pending["status"], "pending");
        assert_eq!(archive.pending(10)?.len(), 1);
        drain_at(
            &Archive::open(&root)?,
            10,
            |samples| {
                assert_eq!(samples.len(), 16000);
                Ok(transcript("meeting notes"))
            },
            || Ok(now + 3_600_000),
        )?;
        let empty = Filters::default().read(&reader, vec!["missing".into()], None)?;
        assert_eq!(empty["status"], "no_match");
        assert!(archive.pending(10)?.is_empty());
        let id = archive.query(&Query::default())?[0].id.clone();
        let found =
            Filters::default().read(&reader, vec!["meeting".into(), "notes".into()], None)?;
        assert_eq!(found["entries"].as_array().unwrap().len(), 1);
        assert_eq!(found["entries"][0]["id"], id);
        assert_eq!(found["entries"][0]["audio_available"], true);
        Ok(())
    }
}
