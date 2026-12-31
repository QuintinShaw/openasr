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

`SessionPool` bounds concurrent access to mutable state on owner threads. A request holds its checkout through commit or rollback. Scratch buffers and decoder history belong to the session, not the shared model. See [Granite Speech's CPU session](../crates/openasr-core/src/models/granite_speech/cpu_session.rs) for an example.

### Session invariants

- A cooperatively canceled request leaves the runtime usable for the next request. Reusable sessions reset request-scoped compute state rather than rebuilding shared weights. This is not a guarantee that every mutable checkout survives cancellation: Cohere's CPU candidate rollback retires that checkout and reuses the prepared model on retry.
- Sealed cold loads take a generation ticket before checking the identity of the held file against the sealed store. Eviction revokes the ticket and fences stale in-flight publication; an old builder cannot make its generation resident again. A cache hit is not a substitute for checking the requesting alias.
- Weight accounting deduplicates only handles proven to share the same mapping. Equal content IDs alone do not let two independent mappings or device allocations share a charge.
- Backend plugin schema 4 retains `ggml_revision` in the descriptor for older readers. ABI compatibility uses the compiled `ggml_host_surface_sha256`; the revision is provenance, not the compatibility key.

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
| Verified CPU reuse across requests | `models/sealed_cpu_session.rs` |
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
