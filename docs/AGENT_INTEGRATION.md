# Agent Integration

How to point a coding agent (Claude Code, Codex, or any other agent that can
run a shell / call a local HTTP API) at OpenASR. Two independent paths:

1. **Skill + CLI** -- the agent shells out to the `openasr` binary directly.
   This is the primary, recommended path: no server process, no network
   surface, works offline.
2. **Local OpenAI-compatible HTTP API** -- for agents/tools that only speak
   HTTP (or want a long-lived local daemon instead of spawning a process per
   request).

Both paths are local-first by default: no telemetry, no silent cloud fallback,
no implicit model download (see [SECURITY](../SECURITY.md) and
[AGENTS.md](../AGENTS.md#product-boundaries)). Remote compute is available only
when explicitly paired and enabled.

For read-only access to an existing local transcript archive, see the
[archive CLI](ARCHIVE.md).

## 1. Skill (CLI) path

The published Skill lives at [`skills/openasr/SKILL.md`](../skills/openasr/SKILL.md)
and follows the [`vercel-labs/skills`](https://github.com/vercel-labs/skills)
convention: any file host on GitHub is a valid registry entry, no separate
publishing step. Install it into a project with:

```bash
npx skills add QuintinShaw/openasr --skill openasr --agent codex
npx skills add QuintinShaw/openasr --skill openasr --agent claude-code
# or interactively: npx skills add QuintinShaw/openasr
```

Install the CLI separately using the [CLI quickstart](../README.md#cli-quickstart).
The entry Skill resolves the active executable and runs `openasr skill` to
load the first-transcription guide built into that binary. It checks this
capability directly because a different installation can shadow a new build
on PATH. In the agent, ask to transcribe a local audio file and return the
JSON file plus a timestamped quotation.

- Start with `openasr transcribe recording.wav --offline -f verbose_json`.
  Add `--diarize` for speakers. A saved default takes priority over automatic
  local selection. Use `--model ID:QUANT` to override it for this run.
- Exit 4 with a resolvable plan includes one `missing_packs` JSON line on
  stderr for JSON and verbose JSON formats. Read `packs` and `download_bytes`
  together and ask for permission before pulling. A license that requires
  acceptance needs separate approval. If the catalog or a saved default is
  unavailable, follow the diagnostic and ask before changing the selection.
- `openasr list --json` returns installed pack records (an array, including
  `model_id` and quantized `pull`). Empty is `[]`.
- `openasr show ID --json` returns one exact catalog/registry ID. An unknown
  ID fails with a nonzero status. Catalog-specific fields are null for
  registry-only cards. Before proposing a download, inspect
  `update_required_to` (null when no update is required) and
  `requires_license_acceptance` with `license_url`. In an offline workflow
  set `OPENASR_OFFLINE=1` for all discovery commands. A remote catalog
  override uses its verified local cache; a fresh home can still use the
  built-in signed catalog for the official source. Use `search` for partial names and plain `show PATH`
  for inspecting a local pack.
- With `OPENASR_OFFLINE=1`, `openasr pull REF --from /path/to/model.oasr`
  checks the file against a local verified catalog without fetching metadata.
  An explicit remote catalog also requires its verified cache. A pull without
  `--from` exits with code 4 while offline, even with automatic consent enabled.
- `openasr skill workflows`, `openasr skill devices` and `openasr skill http`
  print the extended guides. The CLI reports its version at both ends. Use
  `openasr skill --help` to check available topics on earlier builds.

### Optional Windows GPU plugins

Check `openasr backend status --json` for host mode and saved selection.
On Windows x64 with a `neutral_dynamic` host, read `recommended_providers`
from `openasr backend status --json`. Preserve an explicit CPU choice.
For example, use `openasr backend plan cuda --json` when Core recommends
`cuda`. The plan reads local metadata. A catalog refresh
requires an explicit `--refresh` and network access.

Review eligibility, any remaining hardware checks, and
`required_download_size_bytes` with the user. A blocked plan cannot install.
After approval, pass the exact `plan_id` to
`openasr backend install cuda --plan-id PLAN_ID --json`.
Append `--enable` if the user also requested a switch. Use `--offline`
for a cache-only installation. Plan changes require a fresh review.
`openasr backend disable` clears the saved selection without removing files.
Check a new CLI process and an actual transcription to confirm execution.

The shared DLL can include multiple GPU targets. A signed `local-trial`
entry permits a local test with an installed model and a bundled recording.
Obtain consent and add `--allow-local-verification` to the reviewed command.
The check picks the smallest eligible installed pack by byte size, independently
of the default model. It does not download a smaller model. Both routes run
one cold pass and three warm passes. The GPU worker has 90 seconds in total.
The CPU worker has 90 seconds to finish its first pass and another 90 seconds
after each validated pass, up to six minutes total. A hung pass still times out.
A positive `OPENASR_GGML_CPU_THREADS` override applies to GGML on both routes,
capped at available parallelism. This does not limit all process threads or
force a fresh benchmark on a valid cache hit.

Windows CUDA, HIP and Vulkan local checks bind the provider's device facts
(including PCI location or memory-domain UUID) to one matching DXGI hardware
adapter by vendor, device, subsystem and revision. Display-only mirrors are
excluded only when Windows confirms they cannot render. Missing or ambiguous
matches fail closed. CUDA also requires the system driver's device UUID and
matching PCI location. Vulkan without PCI bus information can use the
signed backend's unique nonzero Vulkan device UUID. These board-bound checks
survive a reboot with unchanged device facts, regardless of the DXGI LUID.
For HIP and Vulkan with only a PCI slot identity, an identical replacement
in that slot cannot be distinguished across boots. Such receipts remain
bound to the current DXGI adapter LUID and require a new check when it
changes. Run local verification once again for older Windows receipts;
they are not migrated or accepted as proof. In `daemon.log`, look for
`stage=ggml_backend_rejected reason=local_device_fingerprint_mismatch`
when the device binding differs or cannot be established. Rejection codes
omit paths and device identifiers.

On a Windows host with multiple Vulkan adapters, local verification and
subsequent execution use the unique adapter whose PCI vendor matches the
live-probed target. Unknown or ambiguous matches prevent activation.
A change in enumeration order (for example, `Vulkan1` becoming `Vulkan0`)
does not invalidate the receipt. Older receipts recorded for nonzero slots
require a new local check. A driver or physical device change still
invalidates the receipt.
See the [Arc B390 checks](../tooling/windows-backend-qualification/README.md#local-verification-on-a-volunteer-device)
for a diagnostic that leaves the saved selection unchanged.

A successful local check does not certify other devices. Changes to the
artifact, device or driver require verification again. Inert and revoked
entries cannot use this path. A previously selected Vulkan backend can
serve as a fallback without a new download. Clearing the selection also
clears this fallback. For the
discovery and verification steps, see [the device guide](../skills/openasr/references/devices.md).

### Local file batches

```sh
openasr transcribe clips/ --model cohere-transcribe-2.0-nano:q4_k \
  --offline --jobs 4 -f json -o transcripts/
```

Use an installed pack. `--jobs` accepts 1 through 8 for multiple inputs or a directory. The default is one unless the user has [calibrated the installed pack](design/local-calibration.md) on this device. All built-in ASR models can reuse an exclusive runtime for compatible clips up to 30 seconds in the same command. Reading and preparing files can overlap even when the model processes them one at a time. Cohere Transcribe 2 and Nano can also decode multiple rows together. Each clip keeps its own tokens and timestamps. The requested count is an upper bound. Available memory, audio preparation, model support and arrival order can reduce it. Long clips, custom segmentation, speaker identification, subtitle export and unsupported executors keep their usual execution path.

More lanes need extra working memory. A full window can delay the first result, and numerical differences may change a few tokens. Use `--jobs 1` for serial file execution. This option never forces parallel slices within a long recording.

Batch output names use the full input filename plus the format extension. If two inputs in one command would write the same destination, the CLI returns input error 3 before it requests a model or writes any transcript. Use separate output directories for recordings with the same filename. This check also applies with `--continue-on-error`. Use a fresh destination to avoid replacing results from an earlier command. Batch outputs cannot be symbolic links or replace a source recording.

The CLI writes results in input order. A prepared group may already have finished when the first error is reported. By default the CLI preserves earlier outputs and stops before writing later files or dispatching the next group. With `--continue-on-error` it reports failed files, proceeds with the remaining results and exits with an error if any file failed. An input preparation or output write error belongs to that file. A failed shared execution graph can fail every participating clip. The CLI does not replay the failed group on another unapproved device.

See the [offline memory measurements](design/offline-memory.md) for details.

## 2. Local HTTP API path

```bash
openasr pull whisper-small
openasr serve --addr 127.0.0.1:8080 --model whisper-small
```

`--addr` defaults to `127.0.0.1:8080` -- a fixed, predictable port on purpose,
so an agent (or a script) can hardcode the base URL instead of discovering it.
This is independent of the desktop app's sidecar, which negotiates its own
port via a local handshake file and is unaffected by this default.

### Native concurrency

`--max-native-sessions-per-model N` is the single server-side concurrency control
for a resolved native model. The default `N=1` is serial. For eligible offline
Cohere, Moonshine, Qwen, and Whisper direct-GPU requests, the server keeps the
admission permit through queueing and reply, and derives an internal width no
larger than `min(N, 8, runtime-safe width)`. Values above eight admit more work
but are processed in multiple batches. CPU, scheduler-backed, adapter, realtime,
FireRed-AED, and FireRed2 requests use serial execution; translations use the
same offline admission policy. Queue/full errors are retryable `429`; a stopped
or timed-out batch owner returns `503`.

### Loopback trust and API keys

Loopback (`127.0.0.1`) callers are trusted by default: no `Authorization`
header is required. That is deliberate for the common case (an agent running
on the same machine). If you want an explicit credential anyway -- for
example a shared dev box, or just to be strict about who can call the daemon
-- create a key:

```bash
openasr apikey create --name "claude-code-laptop"
# Created API key key_1a2b3c4d5e6f7a8b (claude-code-laptop).
# This is the ONLY time the full key is shown -- store it now:
#
#   oasr_sk_<64 hex chars>
#
# Once any key exists, `openasr serve` requires it (Authorization: Bearer <key>)
# even on 127.0.0.1. Run `openasr apikey revoke key_1a2b3c4d5e6f7a8b` to remove it.
```

Only a SHA-256 hash of the key is ever written to disk
(`~/.openasr/apikeys.json`, permissions `0600`); the plaintext is shown
exactly once, at creation, and cannot be recovered afterward. From that point
on, every loopback request to `serve` -- including `/v1/audio/transcriptions`
-- must carry `Authorization: Bearer <key>`, or it gets `401`. `GET /health`
stays unauthenticated (used for liveness probes).

```bash
curl -s http://127.0.0.1:8080/v1/audio/transcriptions \
  -H "Authorization: Bearer oasr_sk_<...>" \
  -F file=@audio.wav \
  -F model=your-runtime-model-id \
  -F response_format=verbose_json
```

Manage keys with:

```bash
openasr apikey list      # id, name, created-at, key preview (never the full key)
openasr apikey revoke key_1a2b3c4d5e6f7a8b
```

Revoking the last remaining key returns loopback `serve` to its key-free
default.

API keys apply to **manually-launched** `openasr serve` only. The desktop
app's supervisor-managed daemon (identified by the instance-token environment
variable the supervisor sets when spawning it) is exempt: its UI talks to it
over loopback without bearer headers, and its remote access is secured by
TLS + pairing instead -- so creating a key never locks the desktop app out
of its own daemon.

### What API keys do not change

A locally-created API key is a **loopback-only** convenience. Binding `serve`
to a non-loopback address (remote/network access) still requires HTTPS/WSS
and device pairing exactly as before (`--tls-self-signed
--pairing-admin-token-env ...`); an API key never substitutes for that, and
non-loopback binds ignore any configured keys entirely. See the
[Docker / remote-serving section](../README.md#docker) of the root README for
the TLS and pairing flow.

### Endpoints an agent typically needs

- `GET /health` -- liveness + server identity, unauthenticated. Includes
  `model_installed` (a pack is bound) and `model_resident` (0.1.13+: that
  pack's runtime is currently loaded in memory, vs. idle-unloaded or not yet
  loaded this boot).
- `GET /v1/models` -- the pack this process is serving (not the local
  installed inventory; that is `GET /v1/models/local`).
- `GET /v1/devices` -- OpenASR extension (0.1.13+): read-only enumeration of
  this daemon's own ggml compute devices (always `auto` + `cpu`, plus an
  `accelerated` entry when the runtime detects a GPU, plus one `kind: "gpu"`
  row per physical GPU with a stable id) and `default_execution_target`
  (what `auto` resolves to here). Pass a GPU id as `execution_target` to pin
  that card; unknown ids fail closed. Not operator-gated.
- `POST /v1/audio/transcriptions` -- OpenAI-compatible transcription
  (multipart `file` + `model`; `response_format` of `json`, `text`, `srt`,
  `vtt`, `verbose_json`, or `markdown`).
- `POST /v1/audio/translations` -- OpenAI-compatible X->English translation
  (non-streaming; families without a translate task reject it explicitly).

### OpenAI SDK compatibility

Official OpenAI SDKs work against `serve` out of the box for non-streaming
calls (`base_url="http://127.0.0.1:8080/v1"`, any placeholder `api_key`,
or a real key once one exists). Errors use the OpenAI envelope
(`error.{message,type,param,code}`). `verbose_json` carries `language`,
`duration`, segment `id`s, and a top-level `words` array when word
timestamps are requested; it does not fabricate `task`, `usage`, or decoder
internals (`avg_logprob`, `no_speech_prob`, ...). OpenAI parameters with no
local equivalent (`temperature`, `include[]`, `chunking_strategy`,
`known_speaker_*`) are accepted and ignored. SDK `stream=True` (the `stream`
form field) is rejected with an actionable 400: SSE streaming is the
OpenASR realtime protocol behind the `?stream=true` query parameter, not
OpenAI `transcript.text.*` events. When that query-parameter stream is used
for a file job, supplying `transcription_id` enables the same cancelable FIFO
as JSON file jobs; without an id, a busy server returns HTTP 429. Computation
finishes before SSE headers are sent; see [Known Limitations](KNOWN_LIMITATIONS.md).

### Incomplete transcripts

A decode can end before it has described all of its audio -- the shared
degenerate-repeat guard cuts off a model that started looping, or the token
budget runs out before the model finishes. The request still succeeds; the
transcript is simply short. Both JSON formats therefore carry a top-level
`truncated` array (absent when the transcript covers its audio), and every
format sets the existing `x-openasr-truncated` response header plus
`x-openasr-truncated-source-ranges` for non-JSON clients:

```json
"truncated": [
  {
    "slice": 3,
    "reason": "degenerate-repeat-guard",
    "covers_up_to_seconds": 12.5,
    "source_audio_range": { "start_seconds": 42.0, "end_seconds": 60.0 }
  }
]
```

`reason` is `degenerate-repeat-guard` or `budget-exhausted`. `slice` is the
1-based long-form slice and is absent for a single-pass decode.
`covers_up_to_seconds` is absent for families that emit no intra-decode
timestamps -- there is no honest value, and the clip length would read as
"nothing was lost". Treat the presence of an entry, not its anchor, as the
signal. Native decodes report `source_audio_range` in seconds on the original
recording. A truncated single-pass native decode records its window in
`longform.provenance` with a chunk count of one. Older transcripts and custom
backends can omit the range when their provenance lacks a recorded window.
A VAD-packed seam can map to one source boundary or span a
removed gap; the range is still a locator, not an assertion that every sample
between its endpoints reached the model. It lets a client locate a truncated
window even without a model anchor, but is not an exact missing-audio interval:
overlap does not establish that a neighboring decode recovered anything. The CLI prints the same fact as
a `warning:` line on stderr, so it is visible for `text`/`srt`/`vtt`/`markdown`
output too.

In serial native long-form transcription, a repeat guard can trigger one
local retry of a 12–30 second content window. The retry decodes up to six
short, non-overlapping energy slices (at most twelve extra decodes per
request). It uses the selected model and execution policy. Token-history
carry, in-decoder speaker labels, single-pass and parallel decodes skip
this retry. An accepted retry records
`core.native.decode.repeat-recovery:slice=…,parts=…` in long-form provenance.
It requires a preserved prefix and additional speech text. If one middle
window loops after the prefix has been confirmed, its output is discarded.
The warning retains the parent slice number and reports the omitted
window's source range. A second truncated sub-window or an unconfirmed
tail retains the original transcript and warning. Cancellation and integrity
errors propagate. Recovery does not guarantee word accuracy.

`x-openasr-truncated` keeps its existing `<slice>:<reason>[@<seconds>s]`
entries. `x-openasr-truncated-source-ranges` carries matching
`<slice>@<start>-<end>` entries (seconds implied), for example
`3@42.00-60.00`. Both headers expose at most eight entries, then append
`+<n> more`; use JSON for the full list.

To investigate rather than assume recovery, crop the reported source window,
retry it with a shorter longform window, and compare the result before merging
anything back into the original timeline. For example, for the range above:

```bash
ffmpeg -i recording.wav -ss 42 -t 18 -map 0:a:0 -ac 1 -ar 16000 -c:a pcm_s16le suspect.wav
openasr transcribe suspect.wav --model "$MODEL" --offline --chunk-seconds 6 -f verbose_json
```

The retry's segment and word times are relative to `suspect.wav`. Add the crop
start (`42s` here) when comparing them with the source. Check `longform.provenance`
for the effective policy before relying on a requested overlap: a model policy
can reduce it to zero. Input padding can also make adjacent windows decode some
of the same audio even with zero overlap. To compare disjoint windows, use
`--segment-mode energy --segment-overlap-seconds 0 --vad-padding-ms 0` with
the shorter chunk size. Listen at the cuts before merging: a retry can restore
a missing phrase, introduce a new word, or miss a genuine repetition even if
it finishes without a truncation warning.

The OpenASR Skill includes a Python 3 helper for reviewing every repeat-guard
range with the matching PCM WAV and installed model. Run it from the installed
Skill directory (or `skills/openasr/` in a source checkout):

```bash
python3 scripts/retry_truncated.py original.json recording.wav \
  --model "$MODEL" --output-dir retry-review
```

Use the same recording, model variant and language as the original run. You
can select the exact local pack with `--model-pack` and pass `--language` if
the original run specified one. Use a new output directory. If a candidate still
hits the guard inside a smaller source window, the helper retries that region
once in isolation. It retains both attempts. The entries in `remaining_windows`
refer to the original WAV, rounding reported seconds to the nearest frame.
The precision is limited by the timestamps in the original response. A warning on the
entire crop is preserved without repeating the same request. In
`retry-review/review.json`, add the reported crop offset to candidate segment
times and source audio ranges. A truncation's `covers_up_to_seconds` belongs
to its individual decoder window. The helper retries plain transcription.
If the original has speaker labels or aligned word times, check those
annotations against the audio before incorporating any candidate text.

The full parameter-by-parameter matrix and OpenASR extension fields live in the
Skill's [`references/http-api.md`](../skills/openasr/references/http-api.md);
see [Local API](../README.md#local-api) in the root README for the quickstart.
