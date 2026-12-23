use crate::native_segment_cli::{
    audio_preparation_options, resolve_model_source_for_backend, transcribe_with_backend,
};
use anyhow::{Result, bail, ensure};
use clap::{Args, Subcommand};
use openasr_core::{
    BackendKind, NativeExecutionServices, OpenAsrConfig, RequestSource, TranscriptionRequest,
    archive::{Archive, Query, Recorder, RecordingOptions, Track},
};
use std::{
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

mod mcp;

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
        #[arg(long, default_value_t = 20)]
        bitrate_kbps: u32,
        #[arg(long)]
        continuous: bool,
        #[arg(long)]
        dtx: bool,
        #[arg(long, default_value_t = 600)]
        slice_seconds: u32,
        #[arg(long, default_value_t = 500)]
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
        #[arg(long, default_value_t = 50)]
        limit: u32,
    },
    /// Print matching segments as JSON.
    Timeline(Filters),
    /// Search transcript text.
    Search {
        keyword: String,
        #[command(flatten)]
        filters: Filters,
    },
    /// Read one session across tracks.
    Session {
        session: String,
        #[command(flatten)]
        filters: Filters,
    },
    /// Permanently delete one segment or every segment overlapping [start-ms, end-ms).
    Delete {
        #[arg(long, conflicts_with_all=["start_ms","end_ms"], required_unless_present="start_ms")]
        id: Option<String>,
        #[arg(long, requires = "end_ms")]
        start_ms: Option<i64>,
        #[arg(long, requires = "start_ms")]
        end_ms: Option<i64>,
    },
    /// Remove completed audio while retaining the transcript.
    Reclaim { id: String },
    /// Serve read-only MCP tools over stdio for an existing archive.
    Mcp,
}

#[derive(Debug, Args)]
struct Filters {
    #[arg(long)]
    start_ms: Option<i64>,
    #[arg(long)]
    end_ms: Option<i64>,
    #[arg(long)]
    speaker: Option<String>,
    #[arg(long, value_parser=parse_track)]
    track: Option<Track>,
    #[arg(long)]
    id: Option<String>,
    #[arg(long)]
    limit: Option<u32>,
}

fn parse_track(s: &str) -> Result<Track, &'static str> {
    match s {
        "mic" => Ok(Track::Mic),
        "system" => Ok(Track::System),
        _ => Err("expected mic or system"),
    }
}

impl Filters {
    fn query(self, keyword: Option<String>, session: Option<String>) -> Query {
        Query {
            start_ms: self.start_ms,
            end_ms: self.end_ms,
            speaker: self.speaker,
            track: self.track,
            id: self.id,
            limit: self.limit,
            keyword,
            session,
        }
    }
}

pub(crate) fn run(Options { root, action }: Options) -> Result<()> {
    let archive = match &action {
        Action::Mcp | Action::Timeline(_) | Action::Search { .. } | Action::Session { .. } => {
            Archive::open_read_only(&root)?
        }
        _ => Archive::open(&root)?,
    };
    let query = match action {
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
            return drain(&archive, limit, |path| {
                let audio = openasr_core::prepare_audio_input(
                    path,
                    &audio_preparation_options(BackendKind::Native, None, false),
                )?;
                let request = TranscriptionRequest::new(audio.path(), &source.model_id)
                    .with_model_pack_path(source.model_pack_path.clone())
                    .with_source(RequestSource::CliTranscribe)
                    .with_prepared_samples(audio.shared_samples());
                Ok(transcribe_with_backend(&services, BackendKind::Native, request)?.text)
            });
        }
        Action::Timeline(f) => f.query(None, None),
        Action::Search { keyword, filters } => filters.query(Some(keyword), None),
        Action::Session { session, filters } => filters.query(None, Some(session)),
        Action::Delete {
            id,
            start_ms,
            end_ms,
        } => {
            match (id, start_ms, end_ms) {
                (Some(id), None, None) => archive.delete_segment(&id)?,
                (None, Some(start), Some(end)) => {
                    archive.delete_window(start, end)?;
                }
                _ => bail!("expected --id or both window bounds"),
            }
            return Ok(());
        }
        Action::Reclaim { id } => return archive.reclaim(&id).map_err(Into::into),
        Action::Mcp => return mcp::serve(&archive, io::stdin().lock(), io::stdout().lock()),
    };
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &archive.query(&query)?)?;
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
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]])),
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
    mut infer: impl FnMut(&Path) -> Result<String>,
) -> Result<()> {
    let mut failed = 0;
    for entry in archive.pending(limit)? {
        let mut attempt = || -> Result<()> {
            let text = infer(&archive.audio_path(&entry.id)?)?;
            archive.complete(&entry.id, &text, None).map_err(Into::into)
        };
        if attempt().is_err() {
            failed += 1;
        }
    }
    ensure!(
        failed == 0,
        "{failed} archive segment(s) failed; retry pending work with archive transcribe"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use serde_json::{Value, json};

    #[test]
    fn archive_requires_explicit_source_and_complete_deletion_window() {
        for args in [
            vec!["transcribe"],
            vec!["transcribe", "--model", "a", "--model-pack", "b.oasr"],
            vec!["delete", "--start-ms", "1"],
            vec!["delete", "--id", "abc", "--end-ms", "10", "--start-ms", "1"],
        ] {
            assert!(
                crate::Cli::try_parse_from(
                    ["openasr", "archive", "--root", "archive"]
                        .into_iter()
                        .chain(args)
                )
                .is_err()
            );
        }
        assert!(
            crate::Cli::try_parse_from([
                "openasr",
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
    fn archive_retry_preserves_audio_and_read_only_mcp_sees_new_commits() -> Result<()> {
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
        assert!(drain(&archive, 10, |_| bail!("private failure")).is_err());
        assert_eq!(archive.pending(10)?.len(), 1);
        drain(&Archive::open(&root)?, 10, |path| {
            openasr_core::prepare_audio_input(
                path,
                &audio_preparation_options(BackendKind::Native, None, false),
            )?;
            Ok("meeting notes".into())
        })?;
        assert!(archive.pending(10)?.is_empty());
        let requests = [
            json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","clientInfo":{"name":"test","version":"1"},"capabilities":{}}}),
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"delete","arguments":{}}}),
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"get_timeline","arguments":{"root":"other"}}}),
            json!({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"search_memory","arguments":{"keyword":"meeting"}}}),
            json!({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"get_session","arguments":{"session":"demo"}}}),
            json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"get_timeline"}}),
        ];
        let input = requests.map(|r| r.to_string()).join("\n");
        let mut output = Vec::new();
        mcp::serve(&reader, input.as_bytes(), &mut output)?;
        let wire = String::from_utf8(output)?;
        assert!(!wire.contains(root.to_string_lossy().as_ref()));
        let replies = wire
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<serde_json::Result<Vec<_>>>()?;
        assert_eq!(replies.len(), 7);
        assert_eq!(replies[0]["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(replies[1]["result"]["tools"].as_array().unwrap().len(), 3);
        for reply in &replies[2..4] {
            assert_eq!(reply["error"]["code"], -32602);
        }
        for reply in &replies[4..] {
            let rows: Value =
                serde_json::from_str(reply["result"]["content"][0]["text"].as_str().unwrap())?;
            assert_eq!(rows[0]["text"], "meeting notes");
            assert_eq!(rows[0]["audio_available"], true);
        }
        Ok(())
    }
}
