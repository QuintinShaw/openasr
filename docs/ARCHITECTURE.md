# OpenASR architecture

A transcription request crosses three layers. The entry point changes how audio arrives, not how a model is admitted or executed.

```text
1  Interfaces    openasr-cli     openasr-server      openasr-ffi
                 files / mic     HTTP requests       C callers
                         \            |             /
                          v           v            v
2  Engine        openasr-core: audio -> pack verification -> arch/ dispatch
                                models/ -> LoadedModel -> SessionPool
                                            shared         exclusive checkout
                                                   |
                                                   v
3  Compute       nn/ blocks -> ggml graph -> CPU or selected GPU backend
```

## 1. Interfaces and consent

- The CLI reads files or captures audio through `openasr-system-audio`. Remote compute is opt-in; `openasr-client` handles pairing and certificate pinning.
- Server transcription uses a local pack. Only an authenticated operator can install through the server pull endpoint. Shared resolution never downloads a missing model.
- `openasr-ffi` exposes the engine through a [C ABI](../crates/openasr-ffi/include/openasr.h).

Model packs and backend artifacts share the same staged download and single-stream resume path. On resume, the downloader rehashes the actual on-disk prefix and restarts if the server returns a different ETag for the suffix. Invalid or obsolete checkpoints are discarded. The model and backend installers still own their own verification and publication; an ETag never substitutes for the signed SHA-256.

## 2. Model selection and ownership

Model lookups are read-only. Before resolving an installed default, CLI and server startup migrate legacy packs in the configured models directory. `openasr serve` shares one `ServerStartup` preparation with the server. Migration takes the install lock for each variant and publishes verified content before removing its legacy copy. Busy or conflicting records produce warnings and can be retried on a later start.

Verify the [pack](format/OASR_PACKAGE_CONTRACT_V1.md) before dispatch. The [architecture registry](../crates/openasr-core/src/arch/mod.rs) describes 16 model families. It selects the frontend, tokenizer, execution strategy and decode policy. The [family adapters](../crates/openasr-core/src/models.rs) bind tensors and implement model-specific operations. Registry support does not imply [public availability](https://openasr.org/models/).

`SealedModelCache` coordinates construction and eviction. A `LoadedModel` holds immutable state that can outlive one request. Reuse depends on verified content and execution lane, not a filename. The memory broker charges shared mappings once and separate device allocations independently.

`SessionPool` bounds concurrent access to mutable state on owner threads. A request holds its checkout through commit or rollback. Scratch buffers and decoder history belong to the session, not the shared model. FunASR-Nano and FireRed LLM use [`ModelExecutor`](../crates/openasr-core/src/models/model_executor.rs) for both file and streaming views: one thread runs the stages, sharing compatible native bindings. A stage policy can release the encoder and its admission before constructing the decoder. Unsealed packs execute on the same path without idle reuse.

### Session invariants

- A cooperatively canceled request leaves the runtime usable for the next request. Reusable sessions reset request-scoped compute state rather than rebuilding shared weights. This is not a guarantee that every mutable checkout survives cancellation: Cohere's CPU candidate rollback retires that checkout and reuses the prepared model on retry.
- Installation verifies the full digest before sealing an object read-only. Cold and warm execution check the held file's strong identity against the named sealed object under the configured model store; they do not reread the whole pack. A generation ticket fences stale publication on eviction. A cache hit does not authorize a replaced mapping. `openasr model-pack verify` rereads and hashes installed objects, even when already sealed.
- Weight accounting deduplicates only handles proven to share the same mapping. Equal content IDs alone do not let two independent mappings or device allocations share a charge.
- Backend plugin schema 4 retains `ggml_revision` in the descriptor for older readers. ABI compatibility uses the compiled `ggml_host_surface_sha256`; the revision is provenance, not the compatibility key.

### User-data startup

CLI and daemon startups prepare the Core home before using home-backed stores.
Rust embedders that open those stores must call `openasr_core::prepare_user_data`
first on a blocking thread and surface its warnings. Show legacy-artifact
notices on service startup or inventory/diagnostics, not on each command. A plain server router constructor does not
prepare a home; `ServerStartup` does so for the daemon. Explicit pack-only
interfaces continue to verify their pack without preparing unrelated stores.

`default-selection.json` V2 is the only default-model authority. An older
selection without V2 is reset once, without deleting the old files. The public
config field is derived from V2, not written back to disk. Valid settings and
content-addressed model refs stay in place, including an alternate model root.
Pre-CAS installations are reported for re-download, not moved or deleted.

Daemon history upgrades in a SQLite transaction, including the published JSON
index/text format, and reports conflicting IDs or malformed rows without
replacing their source data. The old `never` retention value becomes `forever`;
startup itself does not prune history. Current Voice ID databases are kept.
A legacy `voiceprints.json` stays untouched and prompts re-enrollment.
Unavailable history or Voice ID does not stop startup; their operations still
reject unsupported versions without writing the store. Config and selection
errors stop preparation. A malformed stored history timeline is unavailable for
reading or editing, but does not hide the transcript or its list entry. Downgrade using a separate home or a pre-upgrade copy. Incompatible GPU
selectors do not activate plugins; trust state and dedicated archives are not reset.

## 3. Graph execution

The frontend converts audio into features. Families compose [shared neural blocks](../crates/openasr-core/src/nn/) for attention, convolution, normalization and feed-forward layers. The ggml runtime schedules the graph on the selected device. Shared decode drivers turn its outputs into tokens and handle cancellation. A failed stage returns a typed error, never a fabricated transcript or an implicit remote retry.

A family may use shared blocks, but not another family's private modules. The neural, audio, ggml, device, capacity and pack storage layers do not import concrete families. Model selection belongs to the registry and API routing layers; diarization and punctuation can call their auxiliary models.

## Where model code goes

New and migrated families follow four rules:

1. One decode loop per request. Concurrent server requests use the same single-sequence path, not a shared decode batch.
2. Decoder KV lives once, on the compute backend, and belongs to the request.
3. Cancellation, phrase bias, timestamps, truncation and progress are implemented once, in shared code.
4. Family code never names a backend, reads an environment variable, or checks a model ID or pack digest. It declares capabilities in its architecture row and consumes resolved ones.

| To change | Go to |
| --- | --- |
| What a family is and supports | its row in `arch/` |
| Metadata, tensor names, frontend, prompt, text cleanup | `models/<family>/` |
| Greedy sequence decoding, stop rules, repetition guard | `models/seq2seq_greedy_decode.rs` |
| Frame-synchronous transducer search and streaming transcript delivery | `models/frame_sync_streaming_driver.rs` |
| Causal LLM decoding: prefill, steps, KV | `nn/causal_lm/session.rs` |
| Attention, convolution, encoder and decoder layers | `nn/` |
| Model reuse, concurrency, CPU thread budget | `models/native_execution_services/session.rs` |
| Verified reuse and native stage ownership | `models/model_executor.rs` |
| Memory admission | `models/system_memory_owner.rs` |
| Backend and device choice | `device/` |
| Long audio windows and stitching | `longform/` |
| Downloads and installs | `pull/` |

Transducer search shares the frame cursor, progress, cancellation checks, and
per-frame symbol budget. X-ASR and Nemotron feed the same search from offline
and live encoder chunks. Parakeet TDT predicts its frame advance from the
joint head and feeds one complete encoder result per decode, including each
streaming snapshot. Predictor and acoustic history stay request-local.

Paths are relative to `crates/openasr-core/src/`. Cohere v2 is the smallest complete family to copy from: one weight owner, with decoder state created per request.

For changes, start with [model onboarding](MODEL_ONBOARDING.md), [GPU plugins](RELEASING.md#windows-gpu-plugins) or [contributor checks](../.github/CONTRIBUTING.md).
