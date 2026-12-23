# Local audio archive

Use a dedicated private directory for `openasr archive --root PATH`. Audio,
transcripts, speaker labels and the derived daily Markdown are sensitive local
files. Share only `markdown/` under the archive root for text-only access.
It contains daily `YYYY-MM-DD.md` projections, not audio or the database.
Deleting local records updates those files but cannot retract copies. The database is authoritative; editing Markdown does not update it.
Only ingest recordings you have permission to retain. The CLI does not open
microphones, start system capture or request OS permissions.

## Record and drain separately

```sh
root="$HOME/meeting-archive"
openasr archive --root "$root" record --session demo --track mic \
  --start-ms 1735689600000 --offset-minutes 480 --input mic.s16le
openasr archive --root "$root" record --session demo --track system \
  --start-ms 1735689600000 --continuous < system.s16le
openasr archive --root "$root" transcribe --model whisper-small --limit 50
```

Input is headerless mono 16 kHz signed 16-bit little-endian PCM. Use one
process per track; they can run concurrently. Supply the Unix milliseconds
of each stream's first sample, not the CLI launch time. The local UTC offset
is in minutes (default 0). Close stdin to finish. `--continuous` retains
silence; `--dtx` opts into Opus discontinuous transmission. Defaults are
`--bitrate-kbps 20 --slice-seconds 120 --padding-ms 1500`, with both switches off.
Slices are at most 300 seconds. Silence trimming keeps 1000–2000 ms of
padding and merges overlapping padded intervals. `--bitrate-kbps 12` is
experimental; select it explicitly.

Finalized segments enter a persistent queue. Transcription requires exactly
one installed `--model` or a local `--model-pack /path/to/model.oasr`. It
uses native offline inference without installing anything. Each invocation
claims up to `--limit` jobs (1–1000, default 50), one 15-minute lease at a
time. Inference failures enter backoff; the command continues with eligible
jobs and exits nonzero on failures. Run `backlog` to inspect outstanding
work, retries and failures. Rerun `transcribe` after backoff or lease expiry;
use `retry ID` to requeue an isolated failed job. Successful entries retain
audio. Use Core `Archive::complete` to attach
an optional speaker to an individual segment; the CLI does not infer speakers.

## Read and remove

```sh
openasr archive --root "$root" timeline --start-ms 1735689600000 --end-ms 1735693200000
openasr archive --root "$root" search '会议' 'Meeting' '预算' --track system --limit 10 --max-chars 4096
openasr archive --root "$root" session --id "$segment_id" --context 2
openasr archive --root "$root" session demo --limit 20
```

`session` accepts a session name or `--id ID`, not both. With `--id`,
`--context N` (0–49) includes up to N neighboring segments on each side in
the same session, ordered by start time and ID. `search` accepts 1–32 terms
combined with OR; each matching segment appears once. Pagination and character
budgets apply to the combined result. Common filters:
`--start-ms`, `--end-ms`, `--speaker`, `--track mic|system`, `--id`, `--limit`,
`--offset`, `--max-chars`. Windows match overlapping segments and are half-open
`[start_ms, end_ms)` in Unix milliseconds. Instead of explicit bounds, use
`--last-minutes N` (1–44640, ending at the current UTC time). Search supports
literal CJK text. Use fixed bounds for paging; each request reads current data.

The CLI returns a JSON object with:

- `entries`, ordered by start time then ID. Each has `id`, `session`, `track`,
  `start_ms`, `end_ms`, `offset_minutes`, nullable `text`, `speaker` and
  `verified_ms`, and `audio_available`.
- `status`: `matched` if a returned entry has text; `pending` if only
  untranscribed entries were returned or no match was returned but some
  segments in scope still lack text (keyword and speaker are unknown for
  those segments); otherwise `no_match`.
- `next_offset`: pass this as `--offset` for the next page, or stop at null.
  Offset starts at zero. Limit is 1–100 entries (default 20).
- `truncated`: true when the first transcript exceeds the page budget
  (1–65536 Unicode scalar values, default 8192, metadata excluded). The
  excerpt favors the literal hit. Use `session --id ID --max-chars 65536`
  to expand it. Additional entries that do not fit move to the next page.

**Permanent operations:** `reclaim ID` removes verified audio but keeps the
transcript. Pause both recorders, drain and invalidate buffered frames before
any deletion. `delete --id ID` removes one whole segment. `delete --start-ms A
--end-ms B` or `delete --last-minutes 5` erases only the window across both
tracks and all sessions. Boundary segments are split; surviving audio gets new
IDs and is queued for fresh transcription, not assigned guessed text timings.
Inspect `timeline` first. Local deletion cannot recall exported copies or
responses already sent to clients.
