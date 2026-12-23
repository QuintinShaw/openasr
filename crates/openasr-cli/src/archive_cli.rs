use crate::native_segment_cli::{resolve_model_source_for_backend, transcribe_with_backend};
use anyhow::{Result, bail, ensure};
use clap::{Args, Subcommand};
use openasr_core::{
    BackendKind, NativeExecutionServices, OpenAsrConfig, RequestSource, TranscriptionRequest,
    archive::{Archive, Query, Recorder, RecordingOptions, Track},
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
    /// Requeue a failed segment.
    Retry { id: String },
    /// Pause both tracks first. Permanently erase one segment or a sample window.
    #[command(group(clap::ArgGroup::new("target").args(["id","start_ms","last_minutes"]).required(true)))]
    Delete {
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
        Action::Backlog | Action::Timeline(_) | Action::Search { .. } | Action::Session { .. } => {
            Archive::open_read_only(&root)?
        }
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
                Ok(transcribe_with_backend(&services, BackendKind::Native, request)?.text)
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
        Action::Backlog => serde_json::to_value(archive.backlog()?)?,
        Action::Retry { id } => return archive.retry_failed(&id).map_err(Into::into),
        Action::Delete {
            last_minutes,
            id,
            start_ms,
            end_ms,
        } => {
            match (id, start_ms, end_ms, last_minutes) {
                (None, None, None, Some(minutes)) => {
                    let (start, end) = recent_window(minutes, now_ms()?)?;
                    archive.delete_window(start, end)?;
                }
                (Some(id), None, None, None) => archive.delete_segment(&id)?,
                (None, Some(start), Some(end), None) => {
                    archive.delete_window(start, end)?;
                }
                _ => bail!("expected --id or both window bounds"),
            }
            return Ok(());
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

// Keep inference outside the store transaction. A racing deletion or another
// worker's completion must still pass the store's conditional commit.
fn drain(
    archive: &Archive,
    limit: u32,
    mut infer: impl FnMut(Vec<i16>) -> Result<String>,
) -> Result<()> {
    drain_at(archive, limit, &mut infer, now_ms)
}

fn drain_at(
    archive: &Archive,
    limit: u32,
    mut infer: impl FnMut(Vec<i16>) -> Result<String>,
    clock: impl Fn() -> Result<i64>,
) -> Result<()> {
    let mut failed = 0;
    for _ in 0..limit {
        let Some(lease) = archive.claim(clock()?, 15 * 60_000)? else {
            break;
        };
        let mut attempt = || -> Result<()> {
            let text = infer(archive.lease_samples(&lease, clock()?)?)?;
            archive
                .commit(&lease, clock()?, &text, None)
                .map_err(Into::into)
        };
        if attempt().is_err() {
            archive.fail(&lease, clock()?, "transcription")?;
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

    #[derive(Parser)]
    struct LocalParser {
        #[command(flatten)]
        _options: Options,
    }

    #[test]
    fn archive_requires_explicit_source_and_complete_deletion_window() {
        for args in [
            vec!["session", "--id", "abc", "--context", "2"],
            vec!["search", "会议", "meeting", "--limit", "2"],
        ] {
            LocalParser::try_parse_from(["archive", "--root", "archive"].into_iter().chain(args))
                .unwrap();
        }
        for args in [
            vec!["session"],
            vec!["search"],
            vec!["session", "demo", "--context", "2"],
            vec!["session", "--id", "abc", "--context", "50"],
            vec!["session", "demo", "--id", "abc"],
            vec!["delete", "--last-minutes", "5", "--id", "abc"],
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
        for action in [Action::Backlog, Action::Timeline(Filters::default())] {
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
        drain(&archive, 2, |_| Ok("demo会议".into()))?;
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
                Ok("meeting notes".into())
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
