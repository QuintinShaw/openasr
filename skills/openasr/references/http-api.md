# OpenASR local HTTP API reference

Reference for the local `openasr serve` API. Compute routes never download models
implicitly and fail closed on requests they cannot execute. Installation is an
explicit operator action, separate from transcription.

## Contents

- Starting the server
- Endpoints
- OpenAI parameter compatibility matrix
- Response shapes
- Using the OpenAI SDK
- Errors
- Streaming (OpenASR SSE, not OpenAI events)
- API keys and remote binds
- OpenASR extension fields

## Starting the server

Choose an installed reference from `openasr list --json` and launch the
server as a managed background process on loopback:

```bash
openasr serve --model MODEL:QUANT
```

The default address is `127.0.0.1:8080`. Use `--addr` with a free loopback
port if needed. Keep the process handle. Confirm its PID via `GET /health`
and wait for `model_installed: true` before sending audio. Obtain the request
model ID from `GET /v1/models`. Stop the process you launched after the task
unless the user needs a persistent endpoint.

```bash
curl --fail-with-body -sS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav -F model=REPORTED_ID -F response_format=verbose_json
```

A server can start with no model bound. Install a pack with explicit
consent and select it before sending a compute request. Operators can switch
an installed model through `POST /v1/models/default` (also `PUT`). A blocked
switch returns 202 and queues an activation attempt when idle. Read back the
active selection after a switch. `--model` accepts both bare and quant-pinned
IDs (e.g. `whisper-tiny` and `whisper-tiny:q8`).

## Endpoints

- `GET /health` -- liveness + server identity; never requires auth.
  `{"status","server_version","pid","instance_token","model_installed",
  "model_resident"}`. `model_installed` is whether a pack is bound at all;
  `model_resident` (0.1.13+) is whether that pack's runtime is currently
  loaded in memory -- `false` means the next transcription request pays a
  cold rebuild (idle-unloaded past the `idle_unload` threshold, or not yet
  loaded this boot), not an error.
- `GET /v1/models` -- OpenAI-style list of the served pack
  (`{"object":"list","data":[{"id","object":"model","owned_by":"openasr"}]}`;
  no `created` field).
- `POST /v1/audio/transcriptions` -- OpenAI-compatible transcription
  (multipart form).
- `POST /v1/models/{id}/pull` -- explicit operator-only model installation.
  Paired compute-device tokens cannot start a pull.
- `POST /v1/models/default` (also `PUT`) -- operator-only installed-model
  selection; `POST /v1/models/default/idle-switch/cancel` cancels a pending switch.
- `POST /v1/audio/precise-timeline` -- OpenASR-native forced alignment
  (multipart form). Does not run ASR. Accepts source `file` plus exactly one
  of `transcript` (plain text) or `transcript_json` (timed verbose/json body).
  Optional: `transcription_id`, `language`, `word_timestamps` (default true), `execution_target`,
  `response_format` (`verbose_json` default; `json`/`text`/`srt`/`vtt`/`markdown`).
  With `transcription_id`, uses the shared file FIFO and transcription
  progress/pause/resume/cancel endpoints. Pause applies at segment boundaries;
  cancellation is cooperative. Without an id, busy requests fail with 429.
  SRT/VTT reuse the shared subtitle exporter. Missing Forced Aligner pack,
  unsupported language (tag `ja`/`jp`/`ko`/`kr` or hiragana/katakana/hangul
  in the text), empty normalized text, audio past the timestamp grid, a
  prompt past decoder context (`llm_max_positions`), or a degenerate
  alignment fail closed. Pure-kanji Japanese cannot be identified as
  Japanese: `language=ja` is 400; `language=en` tokenizes each ideograph.
  Paired device tokens may call this compute route; it is not
  operator-only. This compute route never downloads the pack. Listing endpoints
  verify GGUF metadata and the CAS path digest; they do not re-hash the
  whole pack. Integrity of a local file is `openasr model-pack verify`.
- `POST /v1/audio/translations` -- OpenAI-compatible X->English speech
  translation (non-streaming; model families without a translate task reject
  it explicitly).
- `POST /v1/audio/transcriptions/{id}/pause|resume|cancel` -- OpenASR
  extension: control an in-flight request that supplied a `transcription_id`
  form field, including precise-timeline requests.
- `GET /v1/devices` -- OpenASR extension (0.1.13+): read-only enumeration of
  this daemon's own ggml compute devices (`{"object":"devices",
  "default_execution_target","devices":[{"id","name","meta","kind","target",
  "effective_target","provider","memory"?,"memory_total_bytes"?,"memory_free_bytes"?,"selectable"?}]}`).
  Always includes `auto` and `cpu`; an `accelerated` entry (Metal/CUDA/Vulkan/HIP,
  per platform) is present only when the runtime detects one. Each physical GPU
  is also listed as `kind: "gpu"` with a stable id such as
  `vulkan:amd-radeon-rx-7900-xtx` (not a `VulkanN` ordinal). `default_execution_target`
  is what `auto` resolves to on this daemon (`cpu` or `accelerated`). Not
  operator-gated -- same local-auth layer as `/v1/models`. Intended for a UI's
  execution-target picker; reflects the daemon's own runtime, not a remote
  sidecar's.

## OpenAI parameter compatibility matrix

Behavior of each OpenAI `audio/transcriptions` request parameter:

| OpenAI parameter | OpenASR behavior |
| --- | --- |
| `file` | Supported (multipart). Common formats decode in-process; unsupported codecs may require a system decoder or configured ffmpeg on the server. |
| `model` | Required. Must name the loaded pack (quant-tag tolerant, e.g. `whisper-tiny:q8` matches a bare `whisper-tiny` pack). Anything else is a 400; this request never downloads or switches models. |
| `language` | Supported as a language hint where the model family supports one. |
| `prompt` | Forwarded to the model; families without prompt support reject it with an explicit error instead of ignoring it. |
| `response_format` | `json` (default), `text`, `srt`, `vtt`, `verbose_json` supported; `markdown` is an OpenASR extension. `diarized_json` is not supported (use the `diarize=true` extension field and read per-segment `speaker`). |
| `timestamp_granularities[]` | `segment` (always present) and `word` supported; `word_aligned` is an OpenASR extension that requires the forced-aligner capability pack and fails closed when it is missing. Unlike OpenAI, `verbose_json` is not strictly required. |
| `stream` (form field) | `true` returns 400 with an actionable message. Explicit `false` is accepted. OpenAI SDK `stream=True` cannot work because the SSE protocol is OpenASR's, not `transcript.text.*` events -- see "Streaming" below. |
| `temperature` | Accepted and ignored (decoding is deterministic greedy). |
| `include[]` (`logprobs`) | Accepted and ignored; no logprobs in responses. |
| `chunking_strategy` | Accepted and ignored; long-form segmentation is automatic and tunable via the OpenASR `segment_mode`/`vad_*` extension fields. |
| `known_speaker_names[]` / `known_speaker_references[]` | Accepted and ignored; use `diarize=true` (+ optional `speakers=N`) instead. |

## Response shapes

- `json`: `{"text", "segments":[{"start","end","text",...}]}` -- OpenAI's
  `json` plus a `segments` extension.
- `verbose_json`: language (English name, when reported), duration (last
  segment end, seconds), text, segments (`id`, `start`, `end`, `text`,
  `words` when word timing was requested, `speaker` / `speaker_label` /
  `speaker_profile_id` when diarizing), flattened top-level `words` when
  word timing was requested. When `return_speaker_embeddings=true`, also
  `speaker_embeddings` (label-to-vector map) and sibling
  `speaker_embedding_space`.
  Not produced: `task`, `usage`, and per-segment decoder internals
  (`seek`, `tokens`, `avg_logprob`, `compression_ratio`, `no_speech_prob`).
  Plain `json` never includes `speaker_embeddings` / `speaker_embedding_space`.
- `text`, `srt`, `vtt`: plain bodies, same as OpenAI. `markdown` (extension)
  renders a `# Transcript` document.

## Using the OpenAI SDK

Non-streaming calls work out of the box:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
with open("audio.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        model="<installed-model-id>",
        file=f,
        response_format="verbose_json",
        timestamp_granularities=["word"],
    )
print(result.text)
```

`api_key` can be any placeholder unless an API key was created (below). Do
not pass `stream=True` -- the server rejects it with a 400 explaining why.

## Errors

OpenAI-style envelope with every key clients expect:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": null}}
```

Statuses: 400 (invalid/unsupported/fail-closed refusals, including
model-not-loaded), 401 (missing/bad API key when keys exist), 403
(`authorization_error` when a remote-compute device token requests
`return_speaker_embeddings`), 404, 409 (canceled), 413 (upload too large),
429/503 (busy), 507 (disk full).
Messages are self-describing; surface them verbatim.

## Streaming (OpenASR SSE, not OpenAI events)

`POST /v1/audio/transcriptions?stream=true` (query parameter, not form
field) returns `text/event-stream` with OpenASR realtime events (observed
one-shot sequence): `session.created`, `session.configured`,
`audio.input.started`, `segment_start`, `transcript.final`, `final`,
`segment_end`, `audio.input.stopped`, `session.closed`, `done` (or an
`error` event on failure). It does not
emit OpenAI `transcript.text.delta`/`transcript.text.done`, so OpenAI SDK
streaming clients cannot parse it; consume it with an SSE library instead.
`response_format=srt|vtt` is rejected for streaming. Live microphone/system
audio uses a WebSocket session instead of this one-shot SSE path.

## API keys and remote binds

Loopback needs no credential by default. To require one anyway:

```bash
openasr apikey create --name "my-agent"   # plaintext shown exactly once
```

On a manual loopback server started with keys, every request except `GET /health` needs
`Authorization: Bearer oasr_sk_...` (the OpenAI SDK sends this automatically
when the key is passed as `api_key`). `openasr apikey list` / `revoke`
manage keys. A manually started server loads the keys at startup. Verify
the running instance after changes and arrange an authorized restart if needed.
The Desktop-managed daemon does not use these manual API keys. Keep keys out of logs and chat.

API keys are a loopback-only convenience: binding to a non-loopback address
always requires TLS + device pairing (`--tls-self-signed
--pairing-admin-token-env ...`); see the repo README's "Docker" section.

## OpenASR extension fields

Multipart form fields beyond the OpenAI set (all optional, all validated --
unsupported combinations fail closed with explicit errors):

- `task` (`transcribe`|`translate`), `punctuate`
- Rumble-2-Flash file transcription accepts three boolean fields. Defaults
  are `digits=true` (write numbers as digits), `filler=false` (omit fillers)
  and `verbatim=true` (keep repetitions). These guide the decoder. Omit all
  three fields for other models, which reject even explicit `false` values.
- Choose either `diarize=true` to allow matching enrolled voices or
  `anonymous_diarize=true` to skip identity lookup. Both default to false.
  An explicit `speakers` count or `speaker_segmenter` requires one of these modes.
  For local Nemotron uploads, set `speaker_segmenter=nemotron-3-diarization`
  and omit `speakers`. Remote device tokens cannot override the host segmenter.
- `return_speaker_embeddings=true` requires either diarization mode and
  `response_format=verbose_json`. Export requires a speaker embedder and
  sufficient clean speech for each exported vector. Default requests omit embeddings.
  When set, `verbose_json` adds a WhisperX/Speakr-compatible
  `speaker_embeddings` map (`SPEAKER_00` -> vector) plus a sibling
  `speaker_embedding_space` object (`model_id`, `pack_fingerprint`,
  `dim`, `normalization: "l2"`). These are biometric-derived data and
  are returned only on an explicit request. A remote-compute device
  token requesting this field is rejected with HTTP 403
  `authorization_error`; operator and loopback clients are not
  restricted. Streaming (`?stream=true`) rejects the field with 400.
- `speaker_embedding_policy=strict|best_effort` requires `return_speaker_embeddings=true`.
  The default `strict` fails if a speaker lacks sufficient clean speech. With
  `best_effort`, the transcript and diarization are retained, and only valid
  vectors appear in `speaker_embeddings` (possibly `{}`). When any are missing,
  `speaker_embeddings_omitted` maps each skipped label to its reason, e.g.
  `{"SPEAKER_01":"insufficient_clean_speech"}`. Authorization, missing packs,
  inference failures and invalid vectors still fail the request. Short clean
  turns can supply export evidence without relaxing enrolled-person matching.
- `hotword`/`phrase_bias` (repeatable) + `hotword_boost`/`phrase_bias_boost`
- Long-form segmentation: `segment_mode` (`off|auto|fixed|energy|vad`),
  `chunk_seconds`, `segment_overlap_seconds`, `vad_threshold_db`,
  `vad_min_silence_ms`, `vad_padding_ms`, `min_segment_seconds`,
  `suppress_silent_slices`
- Runtime: `inference_threads`, `execution_target` (`auto|cpu|accelerated` or a physical GPU id from `GET /v1/devices`). Unknown ids are 400 and list the current ids. Serve-level default: `OPENASR_DEVICE`.
- Control: `transcription_id` (enables pause/resume/cancel endpoints)
