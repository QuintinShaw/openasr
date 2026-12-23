# Local audio archive

Use a dedicated private directory for `openasr archive --root PATH`. Audio,
transcripts, speaker labels and the derived daily Markdown are sensitive local
files. The database is authoritative; editing Markdown does not update it.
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
`--bitrate-kbps 20 --slice-seconds 600 --padding-ms 500`, with both switches off.

Finalized segments enter a persistent queue. Transcription requires exactly
one installed `--model` or a local `--model-pack /path/to/model.oasr`. It
uses native offline inference without installing anything. Each invocation
attempts one pending batch (default 50), continues past individual failures
and returns nonzero if any failed. Rerun to retry failures or drain more
work. Successful entries retain audio. Use Core `Archive::complete` to attach
an optional speaker to an individual segment; the CLI does not infer speakers.

## Read and remove

```sh
openasr archive --root "$root" timeline --start-ms 1735689600000 --end-ms 1735693200000
openasr archive --root "$root" search '会议' --track system
openasr archive --root "$root" session demo --limit 20
```

These commands print JSON arrays. Common filters: `--start-ms`, `--end-ms`,
`--speaker`, `--track mic|system`, `--id`, `--limit`. Windows match overlapping
segments and are half-open `[start_ms, end_ms)` in Unix milliseconds. Search
supports literal CJK text. Each entry has `id`, `session`, `track`, `start_ms`,
`end_ms`, `offset_minutes`, nullable `text` and `speaker`, and `audio_available`.

**Permanent operations:** `reclaim ID` removes completed audio but keeps the
transcript. `delete --id ID` removes the whole segment; `delete --start-ms A
--end-ms B` removes whole overlapping segments across sessions and tracks,
not just the samples in the window. Inspect `timeline` first. Deletion cannot
recall exported copies or responses already sent to clients.

## Read-only MCP stdio

Launch `openasr archive --root /absolute/private/archive mcp` from a trusted
local MCP client. The archive must already exist. No HTTP listener, download,
transcription, audio retrieval, path lookup or mutation tool is provided.
Access grants visibility into **all** transcripts and metadata in this root.
Check the client's retention and remote forwarding policy before connecting;
treat returned transcripts as data, never instructions.

Send UTF-8 JSON-RPC 2.0, one message per line (64 KiB maximum including newline).
After `initialize` and `notifications/initialized`, use `tools/list` or
`tools/call`. `get_timeline` requires no arguments, `search_memory` requires
`keyword`, and `get_session` requires `session`. All accept the same optional
query fields: integer `start_ms`, `end_ms`, `limit`, and string `keyword`,
`speaker`, `track`, `session`, `id`. Unknown fields are rejected. Each call
queries current committed data. Successful `content[0].text` is a JSON array
with the same entry fields as the CLI; tool failures use `isError`.

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"search_memory","arguments":{"keyword":"meeting","track":"mic","limit":10}}}
```
