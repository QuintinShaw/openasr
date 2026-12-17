# Transcribe a local recording

Use the absolute CLI that printed this guide. Keep OPENASR_OFFLINE=1.
Run once with absolute paths and a fresh output file.

```sh
openasr transcribe /path/recording.wav --offline -f verbose_json -o /path/transcript.json
```

Honor a requested model with --model ID:QUANT. Otherwise the CLI uses the
saved default or chooses a compatible installed pack for ordinary files.
Inspect `openasr list --json` only to resolve an explicit choice or diagnose
a mismatch. For a supplied pack use --model-pack with its matching model ID.

For speaker labels add --diarize. Only set --speakers N for a known count.
To deliver a labelled document, subtitles and timing data together use a
fresh directory.

```sh
openasr transcribe /path/meeting.wav --diarize --offline -f markdown -f srt -f verbose_json -o /path/results
```

Check exit status and read the output. Multiple formats give meeting.wav.md,
meeting.wav.srt and meeting.wav.verbose.json. Check text, segments, truncated,
timeline_quality and timeline_degraded_reason. Quote words and times from
the same segment. Report missing speech, uncertain timing or missing labels.
Check speaker and speaker_label. Keep unverified identities anonymous.

On disk_full, report the required and available bytes if given. Never delete
files automatically. On backend_unavailable, check the current device with
openasr doctor. Preserve explicit choices and any verification failure.

On exit 4 read the missing_packs JSON line on stderr if present. Present
all pulls, download_bytes and licenses together. Ask before any download.
Use `openasr show ID --json` if details are missing. Stop for a required
upgrade or unsupported license. Obtain explicit acceptance at license_url
before --accept-license. Never treat --yes as license acceptance.

Only allow network for approved `openasr pull REF` calls. For local imports
use `openasr pull REF --from /path/model.oasr` offline. Retry the original
request offline with all requested outputs. Never start a duplicate while
a run is loading, overwrite files or silently omit speaker labels.

See `openasr skill devices` for batches, calibration or Windows GPU plugins,
`openasr skill workflows` for alignment and capture, and `openasr skill http`
for local API use.
