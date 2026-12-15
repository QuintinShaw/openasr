# OpenASR workflows

Use the executable selected during setup for every command. Until explicitly approved, set `OPENASR_OFFLINE=1` for discovery and pass
`--offline` for execution. Alignment, native subtitle export and diarization
can trigger capability downloads. Identify missing packs and obtain consent
before downloading. Obtain separate acceptance of any restricted license.

## Quick decision guide

- One-off file/batch transcription -> `openasr transcribe`.
- Device choice, batch tuning or Windows GPU plugins -> `openasr skill devices`.
- Existing manuscript onto audio (word/segment timeline, SRT/VTT) -> `openasr align`.
- Live microphone or system-audio capture -> `openasr live`.
- "What models do I have / can I get" -> `openasr list` / `openasr search`.
- Another tool needs to POST audio over HTTP (or an OpenAI SDK client should
  hit a local endpoint) -> `openasr serve`, see "Local HTTP API" below.

## Transcribing files

```bash
openasr transcribe audio.wav --model whisper-small --offline --format json
```

- Multiple inputs or a directory: pass several paths or a directory; supply
  `-o/--output <dir>` to write the requested formats per input. Use a fresh output directory.
  Check for duplicate output names across input directories first.
  On partial failure keep completed files, report failed inputs, and retry
  only those inputs after correcting the cause. Add `--continue-on-error`
  when the user wants the remaining files processed; failures still give a
  nonzero exit status and are identified in the batch summary.
- `--jobs 1` requests serial output. Omit the flag for automatic scheduling.
  `--jobs 2` through `--jobs 8` set a ceiling for compatible short files
  on a shared native model. Check the requested outputs even when some
  files ran in parallel.
- `openasr recommend --model MODEL:QUANT --json` checks local estimates
  without installing anything. Add `--calibrate` only for a requested
  performance check on an installed pack. This runs bundled recordings and
  saves local timing and memory data that can affect future scheduling.
- `--format` (short `-f`) accepts `text`, `json`, `srt`, `vtt`,
  `verbose_json`, `markdown`; repeat `-f` to write several formats at once as
  sidecar files. With repeated `-f`, pass a fresh directory to `-o` even
  for a single input. Without `-o` the files go beside that input. For
  example, `-f markdown -f srt -f verbose_json -o "./results"` on `talk.wav`
  writes `talk.wav.md`, `talk.wav.srt` and `talk.wav.verbose.json` under
  `results`. Add `--diarize` when speaker labels are requested.
  Native SRT/VTT export preflights the forced-aligner pack.
  If it is missing, `--offline` stops before transcription. Report the named
  dependency and ask before installing it. If the user accepts a transcript
  without subtitles, request JSON alone.
- `--model <id>` selects a model id from the registry (see `openasr search`);
  omit it to use the configured default. If the model is not installed, the
  CLI prompts to download it interactively -- pass `-y/--yes` to accept
  non-interactively, or `--offline` to fail closed instead (use `--offline`
  in any non-interactive/CI context).
- `--diarize` labels speakers (`SPEAKER_00`, ...); `--word-timestamps` asks
  for per-word timing where the model supports it.
- `--benchmark` prints timing (elapsed, audio duration, real-time factor)
  instead of the transcript, for a single input.
- Common audio/video formats decode in-process. Unsupported codecs may need
  a system decoder or external converter; `--ffmpeg-bin <path>` explicitly
  selects ffmpeg. Do not install ffmpeg merely because input is not WAV.

## Aligning an existing transcript

```bash
openasr align audio.wav --transcript script.txt --offline --format srt -o audio.srt
```

Force-aligns a user-provided plain-text manuscript onto audio (no ASR).
Requires the Qwen3-ForcedAligner pack. Without `--offline` the CLI can
install it automatically. A request to align audio does not authorize a download.
`--language` is optional (defaults to `en`); Japanese and
Korean fail closed by language tag (`ja`/`jp`/`ko`/`kr`) and by script
(hiragana/katakana/hangul) even if the hint is `en`. `-f` accepts the same
formats as `transcribe` (`json` default). Punctuation and casing stay in the
returned `text`; the aligner tokenizes by keeping letters/numbers/apostrophes,
stripping other punctuation, splitting on ASCII whitespace, and treating each
CJK ideograph as its own token. Audio preparation uses the same decoder/converter
path as `transcribe`. Do not pass `--benchmark` — that flag is transcribe-only.

Common failure modes:

- Missing model or capability: keep offline mode, identify the exact pack
  and ask for approval before installing. Never infer consent from a flag.
- Unsupported audio container without `ffmpeg`: install `ffmpeg` or convert
  first (`ffmpeg -i in.mp4 -ac 1 -ar 16000 -c:a pcm_s16le out.wav`).
- A partially-supported model/format combination returns an explicit error
  naming the unsupported field rather than silently ignoring it -- surface
  that error text to the user, do not retry blindly.

## Live dictation / capture

Use the source and duration the user requested. The example captures up to
ten seconds from the microphone, streams JSONL, and saves the final transcript:

```bash
openasr live --source mic --model MODEL:QUANT --offline --format jsonl --max-seconds 10 --save dictation.txt
```

Use a fresh save path. `--source system` selects system audio on supported
hosts. Without a duration or stop signal a live session can wait indefinitely.
For open-ended dictation, keep a controllable foreground session and provide
a way to stop it. A duration bounds capture; pending recognition may finish
after capture stops. Read the saved transcript after the session ends; partial
events are provisional and revisions can replace earlier text. Plain text
output prints finals and revisions. See `openasr live --help` for devices.

## Managing models

Before removal, identify the installed pack and impact and obtain confirmation.

```bash
openasr search              # browse the full catalog
openasr search whisper      # filter by name/family
openasr list                # installed packs only
openasr show <id>           # catalog card or a local .oasr pack's details
openasr pull <id>[:<quant>] # download + install (e.g. `pull moonshine-tiny:q8`)
openasr rm <id>             # remove an installed pack
```

Models are distributed as `.oasr` packs (GGUF-backed internally); bare
`.gguf` files are not accepted directly as run input.

## Local HTTP API

Use `openasr skill http` for startup, readiness checks, credentials,
request examples, and shutdown. One-off local file tasks can run directly
with `transcribe`.

## Guardrails

- Do not send audio to a cloud service or enable remote compute as a fallback
  for a local task. This skill's workflow stays local; remote compute requires
  the user's explicit choice and the separate pairing/trust workflow.
- Do not fabricate a transcript or model id -- if a command fails, surface
  the actual error, and for missing-model/consent cases ask the user how to
  proceed rather than guessing `-y` vs `--offline`.
- `.oasr` is the only accepted user-facing pack format.
