[English](README.md) | [简体中文](README.zh-CN.md)

<div align="center">

# OpenASR

**Turn speech into text, entirely on your device.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/QuintinShaw/openasr/actions/workflows/ci.yml/badge.svg)](https://github.com/QuintinShaw/openasr/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/QuintinShaw/openasr)](https://github.com/QuintinShaw/openasr/releases)
[![Downloads](https://img.shields.io/github/downloads/QuintinShaw/openasr/total)](https://github.com/QuintinShaw/openasr/releases)

[Website](https://openasr.org) · [Documentation](docs/DOCS_INDEX.md) · [License](LICENSE)

<img src="https://openasr.org/assets/openasr-desktop-preview-en.gif" alt="OpenASR Desktop App" width="720" />

<sub>Pre-v1 — under active development. CLI flags, API surface, and pack format may change between 0.x releases.</sub>

</div>

---

<div align="center">
<h3><a href="https://openasr.org/download/">Download the Desktop App</a></h3>
<p><strong>macOS</strong> (Apple Silicon) · <strong>Windows</strong> (x64, Windows 10+) · Linux desktop coming soon</p>
</div>

No terminal needed. Install the app, drop in an audio file, and get your transcript — everything runs on your machine.

> This repository is the Apache-2.0 open core behind the desktop app: a Rust CLI, a local OpenAI-compatible HTTP API, and the ggml inference engine. The desktop app wraps the same engine in a native GUI — no hidden network calls.

---

## What it does

- **Transcribe audio files** — single files or entire folders, output as plain text, SRT/VTT subtitles, or JSON with word-level timestamps
- **Live captions** — real-time transcription from your microphone with streaming partial results
- **System audio capture** — caption meetings, lectures, and podcasts by recording what your computer plays
- **Speaker separation** — automatically label who said what
- **Translation** — transcribe and translate to English in one step
- **Local API** — OpenAI-compatible `/v1/audio/transcriptions` endpoint, works with existing SDKs

## Why OpenASR

**Private.** In the default local mode, audio stays on your machine. Remote compute is available only when you explicitly pair and enable it; see [SECURITY.md](SECURITY.md#local-first-security-notes). No telemetry, no silent uploads, and no silent network fallback. The engine either produces a real transcript or tells you why it can't.

**Broad.** Whisper, Qwen3-ASR, Parakeet, Cohere Transcribe, SenseVoice, FireRed, Dolphin, Moonshine, Granite Speech, Fun-ASR-Nano, MiMo-ASR, MOSS, X-ASR, and more. Pick the model that fits your language and workload, through one runtime with CPU, Apple Metal, and optional CUDA, Vulkan, and ROCm/HIP GPU support.

**Open.** The engine is Apache-2.0. Each model pack ships under its own upstream license as recorded in the registry and pack metadata. Every model download is verified against a signed catalog before it runs.

---

## For developers

### CLI quickstart

```bash
# Option A: Homebrew (macOS / Linux)
brew install quintinshaw/tap/openasr

# Option B: one-line installer (macOS / Linux)
curl -fsSL https://dl.openasr.org/install.sh | sh

# Option C: grab a prebuilt binary from Releases
# https://github.com/QuintinShaw/openasr/releases

# Use your default or an installed model. Review missing packs before download.
openasr transcribe recording.wav

# Live mic captions
openasr live

# SRT subtitles with speaker labels
openasr transcribe meeting.wav -f srt --diarize

# Align an existing manuscript onto audio (SRT/VTT/JSON)
openasr align recording.wav --transcript script.txt -f srt -o recording.srt
```

Run `openasr recommend --language en` to check which model and quantization fit this machine before downloading. With a model installed, `openasr recommend --calibrate` compares eligible devices using bundled audio. See [device selection and file batches](docs/design/local-calibration.md).

See [Quickstart](docs/QUICKSTART.md) for a guided walkthrough, or run `openasr --help`.

Using Codex or Claude Code? Install the [OpenASR Skill](docs/AGENT_INTEGRATION.md#1-skill-cli-path), then ask it to transcribe a local recording and quote a timestamped segment. Run `openasr skill` to read the guide bundled with your CLI.

For a folder of recordings, use `openasr transcribe clips/ -o transcripts/`. Leave `--jobs` unset for the local policy or set a ceiling after measuring your model. See [file batching](docs/AGENT_INTEGRATION.md#local-file-batches) for memory limits and partial failures.

On Windows x64, use `openasr backend status` and `openasr backend plan cuda` (or `hip`, `vulkan`) to check eligibility and download size. Installation requires a reviewed plan. A shared DLL still needs approval for your hardware and driver. See [GPU setup](docs/AGENT_INTEGRATION.md#optional-windows-gpu-plugins).

### Local API

```bash
openasr serve

curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav -F model=qwen3-asr-0.6b
```

Drop-in compatible with OpenAI SDKs (`base_url="http://127.0.0.1:8080/v1"`) for transcription. Forced alignment of a user-supplied manuscript is OpenASR-native: `POST /v1/audio/precise-timeline` with `file` + `transcript` (not an OpenAI endpoint). Offline native requests are serial by default. Operators can set `--max-native-sessions-per-model N`; `N` is both the admission limit and, for eligible direct-GPU Cohere, Moonshine, Qwen, and Whisper jobs, the source for an internal batch width capped at 8. CPU, scheduler, adapter, realtime, FireRed-AED, and FireRed2 paths remain serial; translations follow the offline policy. See [Agent Integration](docs/AGENT_INTEGRATION.md) for API key setup and agent workflows.

### Docker

Published images track each core release on
[Docker Hub](https://hub.docker.com/r/quintinshaw/openasr) (runtime binary +
model-registry metadata only; pull models at runtime into a volume mounted at
`/data`). They do not include `bench-suite` fixtures or committed baselines
under `perf/`; run `openasr bench-suite` from a git checkout. The HTTP server
never auto-downloads a pack — install one first:

```bash
docker pull quintinshaw/openasr:latest
docker run --rm -v openasr-data:/data quintinshaw/openasr:latest pull whisper-small
docker run --rm -d --name openasr \
  -p 127.0.0.1:8080:8080 -v openasr-data:/data quintinshaw/openasr:latest \
  serve --addr 0.0.0.0:8080 --model whisper-small --tls-self-signed \
    --pairing-admin-token-file /data/pairing-admin-token
docker logs openasr
# pairing admin token: <token> (saved at /data/pairing-admin-token)

# NVIDIA GPU (requires NVIDIA Container Toolkit; sm_75 / Turing+)
docker stop openasr
docker pull quintinshaw/openasr:cuda-latest
docker run --rm -d --name openasr-cuda --gpus all \
  -p 127.0.0.1:8080:8080 -v openasr-data:/data quintinshaw/openasr:cuda-latest \
  serve --addr 0.0.0.0:8080 --model whisper-small --tls-self-signed \
    --pairing-admin-token-file /data/pairing-admin-token
```

The default command listens on `0.0.0.0:8080` with HTTPS (`--tls-self-signed`)
and device pairing. Unauthenticated `/v1/*` calls return 401 until a client is
paired; `GET /health` stays a liveness probe. Use `curl -k` (or pin the
self-signed certificate) when talking to the container directly.

**Token.** On first start, if `OPENASR_PAIRING_ADMIN_TOKEN` is unset, the server
generates a random token, writes it owner-only to `/data/pairing-admin-token`,
and prints `pairing admin token: … (saved at /data/…)` to stdout on that first
generate. Later starts reuse the file and do not reprint the secret. Supply
your own with `-e OPENASR_PAIRING_ADMIN_TOKEN=…`. Reuse a volume at `/data` so
the generated token and pairing registry survive restarts.

**Pair a client.** In the desktop app, add this server as a remote and approve
with the admin token. Over the API: `POST /v1/pairing/requests` with a device
name, then `POST /v1/pairing/requests/{id}/approve` with
`Authorization: Bearer <token>`. Transcription then uses the issued device
credential, not the admin token.

**Behind a TLS-terminating reverse proxy.** Override the command to drop
`--tls-self-signed` and set `OPENASR_ALLOW_INSECURE_NON_LOOPBACK=1`. That env
only waives TLS, and only on a trusted boundary; device pairing stays
mandatory. Do not set it on an untrusted network.

```bash
docker run --rm -d --name openasr \
  -p 127.0.0.1:8080:8080 -v openasr-data:/data \
  -e OPENASR_ALLOW_INSECURE_NON_LOOPBACK=1 \
  quintinshaw/openasr:latest \
  serve --addr 0.0.0.0:8080 --model whisper-small --pairing-admin-token-file /data/pairing-admin-token
```

| Tag | Platforms | Notes |
| --- | --- | --- |
| `latest`, `<version>`, `sha-<short>` | `linux/amd64`, `linux/arm64` | CPU |
| `cuda-latest`, `cuda-<version>`, `cuda-sha-<short>` | `linux/amd64` | CUDA 13.2 runtime; fail-closed if no GPU is visible |

Vulkan, ROCm, and musl builds ship as GitHub Release archives only (not as
images). Local source builds: `Dockerfile` / `Dockerfile.cuda` and
`compose.yaml`. Longer guide (tags, compose, networking):
[openasr.org/docs/docker](https://openasr.org/docs/docker/).

### Building from source

```bash
git clone --recurse-submodules https://github.com/QuintinShaw/openasr.git
cd openasr
cargo build --release -p openasr-cli
```

Requires Rust (pinned via `rust-toolchain.toml`), CMake, and a C/C++ toolchain. Full build setup and development workflow in [CONTRIBUTING.md](CONTRIBUTING.md).

## Models

Browse the current published models, languages, and quant tiers at [openasr.org/models](https://openasr.org/models/) or from the CLI:

```bash
openasr search            # browse available models
openasr pull whisper-small  # install one
```

Benchmarks from the committed performance baseline are in [Performance](perf/PERFORMANCE.md).

## Documentation

| | |
|---|---|
| [Docs Index](docs/DOCS_INDEX.md) | Full documentation map |
| [Quickstart](docs/QUICKSTART.md) | First transcript in three commands |
| [FAQ](docs/FAQ.md) | Common questions answered |
| [Known Limitations](docs/KNOWN_LIMITATIONS.md) | What works and what does not yet |
| [Roadmap](docs/ROADMAP.md) | What is planned next |
| [Architecture](ARCHITECTURE.md) | Crate map and transcription pipeline |

## Contributing

Contributions welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for build setup, branch naming, and the PR checklist.

## License

[Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

The ggml inference backend is MIT-licensed. Each model pack's license is defined by its registry entry and pack metadata; packs may use Apache-2.0, MIT, CC-BY, FunASR, or other upstream terms. This is not an exhaustive license guarantee. See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for the projects and model authors OpenASR builds on.

## Trademarks and branding

The OpenASR name, logo, and official app icons are reserved. Apache-2.0 covers the code, not the brand. Third-party products may say **“Powered by OpenASR”** and must not use OpenASR as their primary product name or imply official endorsement. Official apps are published only by the project operators.

- [TRADEMARKS.md](TRADEMARKS.md) — name, logo, and official-app reservation
- [BRANDING.md](BRANDING.md) — practical product-identity checklist
- [XCFRAMEWORK-DISTRIBUTION.md](XCFRAMEWORK-DISTRIBUTION.md) — shipping iOS/macOS apps that embed the SDK
