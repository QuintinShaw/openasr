# Local audio archive

Use a dedicated private directory for `openasr archive --root PATH`. Audio,
transcripts, speaker labels and the derived daily Markdown are sensitive local
files. Share only `markdown/` under the archive root for text-only access.
It contains daily `YYYY-MM-DD.md` projections, not audio or the database.
Deleting local records updates those files but cannot retract copies. The database is authoritative; editing Markdown does not update it.
Only ingest recordings you have permission to retain. The CLI does not open
microphones, start system capture or request OS permissions.

The current SQLite schema rejects unreleased development archives from before
trigram indexing and timed transcripts. Use a new dedicated root; opening an old
database does not migrate it.

Run `openasr skill memory` for the bundled read-only guide and
`openasr skill memory-example` for a synthetic query and its sample transcript.
Neither command opens an archive.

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

## Capture encoding profile

Default 20 kbps voice-gated recording (neither `--continuous` nor `--dtx`)
uses Opus complexity 0 for both its voice-activity detector and stored audio.
This lowers capture CPU at a small speech-accuracy cost. Continuous 20 kbps
capture, `--dtx`, and all other bitrates keep libopus's normal encoding
complexity; clip editing and audio verification paths are unchanged.

On the nine-case public archive quality matrix, default 20-vad measured
against decoded PCM: WER +1.34 percentage points, CER -0.40 points, DER +0.05
points, and voice-match accuracy unchanged (+0.00 points), with no audio-loss
or new text alerts. Against the previous default recording profile it measured
WER +0.50 points, CER -2.01 points, DER +0.04 points, and voice accuracy
unchanged. The matrix uses fixed synthetic and public archive fixtures, not
every microphone or room; noisy-condition transcripts should still be checked
before relying on these tradeoffs.

Core capture callers can use `FrameWorker::drain_while` to check authorization
before taking each queued frame. One already admitted frame may finish dispatch
after revocation. Call `FrameWorker::clear` on revocation to discard the remaining
queue and clear the tap; resume with a new lane.

Finalized segments enter a persistent queue. Transcription requires exactly
one installed `--model` or a local `--model-pack /path/to/model.oasr`. It
uses native offline inference without installing anything. Each invocation
claims up to `--limit` jobs (1–1000, default 50), one 15-minute lease at a
time. Inference failures enter backoff; the command continues with eligible
jobs and exits nonzero on failures. Run `backlog` to inspect outstanding
work, retries and failures. Rerun `transcribe` after backoff or lease expiry;
a deletion or expired lease fences out stale results without stopping the
rest of the batch. Successful entries retain audio and store ASR segment
times in milliseconds relative to each clip's start, not wall-clock time.

After three unsuccessful attempts, a job is isolated. List retry IDs with
`openasr archive --root "$root" failed --offset 0 --limit 20`. This read-only
command returns a JSON array of IDs in publication order, without transcripts
or diagnostics. Increase the zero-based offset by the page size (1–100,
default 20) until a short page. Pages reflect current state; finish listing
before changing jobs. `retry ID` resets one failed job's attempt budget;
run `transcribe` again to process it.

Use Core `Archive::complete` to attach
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

Core callers can use `Query::validate()` before opening an archive, including
when there is no archive to query. `Archive::query` uses the same validation.
With a segment ID and absent or zero context, it looks up only that segment
and still applies all filters and pagination.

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

Use `openasr archive --root "$root" markdown-status` to check `markdown_pending`.
If true, daily files may be missing or stale. Stop sharing them, fix the output
path or disk issue, run `openasr archive --root "$root" rebuild-markdown`, then
check status again. A projection error after a database commit does not mean the
transcript should be resubmitted or the deletion repeated.

**Permanent operations:** `reclaim ID` removes verified audio but keeps the
transcript. Pause both recorders, drain and invalidate buffered frames before
any deletion. `delete --id ID` removes one whole segment, including an
unrecoverable unfinished segment. `discard-unresolved ID` explicitly discards
an unfinished file or orphan by exact ID without removing published audio. `delete --start-ms A
--end-ms B` or `delete --last-minutes 5` targets the window across both
tracks and all sessions. Audio boundaries are split; surviving audio gets new
IDs and is queued for fresh transcription, not assigned guessed text timings.
If audio has already been reclaimed, the smallest removable unit is an ASR
timing span supplied via `Archive::commit_timed`, or the entire segment for
untimed text. By default, if a boundary cuts through such a unit, the **entire
window deletion is refused on both tracks**. Core returns
`ArchiveError::TextExpansionRequired` with counts; neither `delete_window` nor
`delete_window_report` authorizes removing text outside the window. Exact
boundaries and fully covered units need no additional consent.

Only after separate, explicit user approval for the additional loss, use
`delete --start-ms A --end-ms B --allow-text-expansion` or Core
`delete_window_allow_text_expansion`. Never retry automatically with this flag.
This removes the smallest intersecting text units in full, including any text
outside the window. Audio is still clipped exactly. Window deletion prints JSON with
`affected_segments`, `indivisible_segments` (untimed boundary losses) and
`crossing_spans` (timed units crossing a boundary).
Timed commits accept whitespace differences at segment boundaries only. The
original transcript and its separators are stored verbatim; punctuation,
case and whitespace inside each unit must match. No timing is inferred.

Inspect `timeline` first. Local deletion cannot recall exported copies or
responses already sent to clients.
