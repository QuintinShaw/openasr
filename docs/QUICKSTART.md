# Quickstart

Get a real transcript on your own machine in three commands. OpenASR is
local-first by default: native is the default backend, audio stays on your
machine unless you explicitly pair and enable remote compute (see
[SECURITY.md](../SECURITY.md#local-first-security-notes)), and there is no
telemetry.

> Building from source compiles the ggml backend, so clone recursively and have a
> C/C++ toolchain available (`cmake`, a compiler, and on Linux `libasound2-dev`).
> The first build takes several minutes while ggml compiles; later builds are
> incremental. See [README](../README.md#building-from-source) for the full build notes.

## 1. Build

```bash
git clone --recurse-submodules https://github.com/QuintinShaw/openasr.git && cd openasr
cargo build --release -p openasr-cli
# the binary is target/release/openasr -- put it on your PATH, or prefix the
# commands below with `cargo run -p openasr-cli --`.
```

## 2. Transcribe

```bash
openasr transcribe audio.wav
```

For ordinary files, an explicit model takes priority, followed by your
saved default and a compatible installed model. This choice does not change
your settings. In an empty library the initial model is Qwen3-ASR 0.6B Q4
unless you request a different model or a specific language. Add
`--diarize` for speaker labels. The CLI shows the required downloads together
before asking for approval. Use `--offline` to prevent downloads or `--yes`
to approve automatic downloads. Restricted licenses require separate consent.

### Anonymous file diarization

`nemotron-3-diarization` is an optional Sortformer file diarizer in the public
catalog (`openasr pull nemotron-3-diarization:fp16` or `:q8`; for offline local
conversion, see [tooling/nemotron/README.md](../tooling/nemotron/README.md)).
Use an ASR model without in-decoder speaker separation, plus the forced aligner
for models without native word timestamps (or when coarse segments span multiple
speakers). With Whisper Small and the aligner installed, run:

```bash
openasr transcribe audio.wav -m whisper-small --anonymous-diarize --speaker-segmenter nemotron-3-diarization --offline
```

Nemotron detects up to eight speakers automatically (omit `--speakers`) and
requires no voice embedder for anonymous labels; use `--diarize` to match locally
enrolled voices. For local uploads to `/v1/audio/transcriptions`, set
`anonymous_diarize=true` and `speaker_segmenter=nemotron-3-diarization`.
See the [HTTP field rules](../skills/openasr/references/http-api.md#openasr-extension-fields)
for vector export and device restrictions, and [pack setup](DIARIZATION_PACK_PUBLISHING.md)
for offline conversion.

Rust callers matching `VoiceIdSegmenterPreference` exhaustively must handle
the `Nemotron` variant. Automatic selection is unchanged.

### Anonymous speakers on a local Nemotron stream

With a native Nemotron streaming ASR pack active and the local diarization
pack available, send this first message to `/v1/audio/realtime`:

```json
{"type":"session.start","session":{"model":"nemotron-streaming","diarize":true,"speaker_segmenter":"nemotron-3-diarization"}}
```

Omit `speaker_segmenter` to keep the existing behavior. An explicit Nemotron
selection requires `diarize: true` and compatible local packs before audio
starts. Remote device tokens cannot override the host segmenter. A resumed
session retains its selection and speaker numbering. To change models, start
a new session.

Only finalized text receives a `speaker` such as `SPEAKER_00`. Each new
session numbers speakers independently, with no enrollment or identity
matching. Each utterance has at most one label. A speaker change without
a break can therefore yield only the dominant speaker. Ties, dominant
overlap and less than 50 ms of single-speaker evidence yield no label.
Partial text does not wait for a speaker label.

## 3. Pick a model, a format, an output

```bash
openasr recommend --language en                  # compare compatible packs offline
openasr search                                  # browse the catalog
openasr pull whisper-small                      # install another model
openasr transcribe audio.wav -m whisper-small -f srt -o audio.srt
openasr transcribe ./recordings -o ./transcripts   # a whole folder
```

Short flags: `-m/--model` (also `OPENASR_MODEL`), `-f/--format` (`text`, `json`,
`srt`, `vtt`, `verbose_json`, `markdown` -- repeat `-f` to write several at
once), `-o/--output`, `-l/--language` (`auto` or a hint like `en`). `openasr t`
is an alias for `transcribe`. Run `openasr --help` for the full command set, and
see [FAQ](FAQ.md) and [Known Limitations](KNOWN_LIMITATIONS.md) for current
scope.

With a local Rumble-2-Flash pack, file transcription accepts three optional
boolean controls. The defaults write numbers as digits, omit fillers and keep
repeated words. To request spelled-out numbers, keep hesitations and collapse
repetitions, run

```sh
openasr transcribe recording.wav --model-pack ./rumble-2-flash-q8_0.oasr \
  --digits false --filler true --verbatim false
```

For HTTP, send `digits`, `filler` and `verbatim` as multipart fields to
`/v1/audio/transcriptions`. In Rust, pass a `RumbleOptions` value to
`TranscriptionRequest::with_rumble`. Each field accepts `Some(true)`,
`Some(false)` or `None` for the default. These controls guide the decoder.
Other models reject explicit values, including `false`.

For Cohere Transcribe 2 and Transcribe 2 Nano, see the [model IDs, catalog
installation commands and local checkpoint import instructions](../crates/openasr-core/src/models/cohere_v2/README.md#install-from-the-model-catalog).

For private OpenASR model previews, `OPENASR_DOWNLOAD_SOURCE=china` uses the
ModelScope replica first. Set `OPENASR_MODELSCOPE_TOKEN` to a ModelScope token
with read access. Public packs can be downloaded anonymously.

For a local performance check, run `openasr recommend --calibrate --model whisper-small` after installation. The CLI uses bundled speech. A completed check can change how short files run on this machine. Use `openasr transcribe ./recordings --jobs 1 -o ./serial` to request one file at a time. See [calibration and limits](design/local-calibration.md).

## 4. Align an existing transcript

When you already have a verbatim manuscript and want a timeline / subtitles:

```bash
openasr align audio.wav --transcript script.txt -f srt -o audio.srt
```

This does not run ASR. It force-aligns the text onto the audio with the
Qwen3-ForcedAligner pack (`openasr pull qwen3-forced-aligner-0.6b` if it is
not installed). Confirm a missing pack before download. In offline mode the CLI lists the missing packs and stops.
Japanese and Korean fail closed. Formats: `json` (default), `verbose_json`,
`srt`, `vtt`, `text`, `markdown`. The HTTP equivalent is
`POST /v1/audio/precise-timeline` with form fields `file` + `transcript`.
