# Model release audit: cohere-transcribe-v2

| Field | Value |
| --- | --- |
| Family (`models-core.toml` `family`) | cohere-transcribe-v2 |
| Models covered | Cohere Transcribe 2 Full and Nano in FP16, Q8_0 and Q4_K |
| Auditor / date | OpenASR qualification record, 2026-12-11 |
| Core version + commit audited | Core 0.2.1 development builds. Exact release build commit pending. |
| Bench hardware | Apple M1 iMac21,1 with 16 GB RAM on macOS 27.2.1. NVIDIA Tesla T4 (sm_75) on Linux x86_64 with driver 580.82.07. |

**Release artifact acceptance pending (Class C).** The existing qualification runs do not supply all required `build_commit` provenance for the exact release artifacts. Repeat the applicable checks against the final build and signed catalog, with the source commit, binary and pack digests, requested backend and observed placement recorded. Both models remain unpublished in the production catalog.

### Packs and reproduction

| Checkpoint | Upstream revision | FP16 bytes | Q8_0 bytes | Q4_K bytes |
| --- | --- | ---: | ---: | ---: |
| [Full](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | `48365bd792a8542f8a833ee468c261106a9dc80d` | 4,255,182,432 | 2,485,464,672 | 1,202,465,568 |
| [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` | 886,304,032 | 512,011,552 | 402,058,080 |

Q8_0 is the recommended default. The measured 1.20 GB Full Q4_K has SHA-256 `7787c7223a2264217ac0d9936e5ce7c3949c00e7dcd51024e891a521cfac750a`. The measured 402 MB Nano Q4_K is a mixed-precision distribution pack with SHA-256 `c9c99590f6d7ed3e3e623b6f5f660b2c4a7fab15151fe3964ac92afaa12567ba`. The [local importer](../../crates/openasr-core/src/models/cohere_v2/README.md#import-a-local-checkpoint) uses stock quantization and does not reproduce the tuned Nano artifact.

Use the pinned upstream files and [reference dumper](../../tooling/cohere-v2-reference-dumper/dump_golden.py) with Transformers `5cae48904109d566abca842923786e7fd63fd16c`. Run `openasr transcribe fixtures/jfk.wav --model-pack <pack> --language auto --offline --format json` for the short-form check. Use `fixtures/longform_en_zh.wav` for default file segmentation. Reference runs use greedy verbatim decoding and automatic language selection. Compare normalized text with NFKC, case folding and alphanumeric filtering. These public fixtures support reproduction of the short-form and long-form checks. Corpus summaries below report their denominators. The exact sampled FLEURS manifests are not published with this audit.

### Paired performance and accuracy

Each row shows **OpenASR / CrispASR v0.8.58 (`ce620b0c`)**. First result includes process startup. Warm throughput divides audio duration after the first file by processing time. Timings are medians of three trials with warm file caches. The M1 and Full T4 comparison used 28 FLEURS recordings in 14 languages and 4,147 normalized human-reference characters. Warm M1 audio totaled 478.38 s. The Nano T4 comparison used six recordings in six languages and 528 characters. Compare engines within a row.

| Model and backend | First result, s | Warm throughput, × real time | Human-reference character edits |
| --- | ---: | ---: | ---: |
| Full Q4_K, M1 Metal | 0.722 / 0.895 | 18.14 / 18.14 | 266 / 266 |
| Nano Q4_K, M1 Metal | 0.333 / 0.369 | 47.67 / 56.54 | 294 / 286 |
| Full Q4_K, T4 CUDA | 1.055 / 1.329 | 61.18 / 43.52 | 274 / 274 |
| Full Q4_K, T4 Vulkan | 0.986 / 1.332 | 46.12 / 30.44 | 274 / 274 |
| Nano Q4_K, T4 CUDA | 2.927 / 0.803 | 112.82 / 68.47 | 23 / 14 |
| Nano Q4_K, T4 Vulkan | 3.512 / 0.866 | 85.54 / 42.93 | 20 / 13 |

An independent Metal holdout used 56 FLEURS recordings, four per language, with 5,524 normalized human-reference characters. Word edits use 44 recordings with space-delimited references and 894 words. Full FP16, Q8_0 and Q4_K recorded 111, 111 and 112 character edits and 23, 23 and 24 word edits. Nano FP16, Q8_0 and the selected Q4_K recorded 189, 190 and 189 character edits. Nano FP16, Q8_0 and Q4_K recorded 49, 48 and 49 word edits. The selected Nano Q4_K matched official Nano FP16 on 50 of 56 recordings, with eight character edits against the official output. This record does not report a word-edit count for that pack.

The 69.35 s bilingual file split at 32.2 s and 63.2 s on M1 Metal. The six measured packs matched the respective official output after normalization. The Full official output omitted both Mandarin passages, so parity on this fixture does not establish bilingual accuracy. The selected Nano Q4_K matched the normalized official output on M1 CPU and Metal using the entire file, and on T4 CUDA and Vulkan when the three official PCM slices were supplied separately.

| Model and backend | FP16 peak RSS, MiB | Q8_0 peak RSS, MiB | Q4_K peak RSS, MiB |
| --- | ---: | ---: | ---: |
| Full, M1 CPU | 4211.4 | 2523.7 | 1299.7 |
| Full, M1 Metal | 4124.7 | 2436.2 | 1213.7 |
| Nano, M1 CPU | 959.4 | 602.4 | 497.6 |
| Nano, M1 Metal | 898.2 | 541.1 | 435.8 |

RSS is the median peak across three fresh processes on the same 6.96 s fixture. It describes process memory. GPU allocation peaks and Metal wired memory still need measurement.

## 1. Graph & scheduling

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| Graph reuse / persistent session | Supported | Multi-input CLI timing retained model weights between the first and subsequent results. |
| Op fusion opportunities reviewed | Supported | `cohere_v2/graph.rs` and `package_import.rs` implement fused projections and retain split-projection compatibility. Both layouts transcribed JFK. |
| Batching / serve-batch path | Deferred | CLI inputs execute separately. Add a family batch adapter and measure parity and throughput. |
| Encode-decode pipelining | Deferred | Current evidence uses one request at a time. Compare a pipelined route using the same inputs and outputs. |
| Arena / gallocr reuse across steps | Deferred | Session reuse is measured. Profile allocations across decoder steps. |

## 2. Precision & quantization

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| KV cache quantization | Deferred | Measure output parity and memory with a controlled KV precision change. |
| Activation precision policy | Supported | `cohere_v2/runtime_contract.rs` and `graph.rs` bind the tensor types used by this family. |
| Keep-quantized matmul | Supported | Native GGML uses quantized weights. The M1 RSS measurements decrease from FP16 to Q8_0 to Q4_K. |
| Quant tiers complete | Supported | The six listed packs ran the M1 Metal holdout. GPU comparisons cover the Q4_K packs in the paired table. |

## 3. Memory & data movement

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| mmap weight loading | Supported | Native admission maps verified local packs and the T4 runs loaded them through the offline CLI. |
| Resident pool reuse | Supported | First and warm timings were collected within the same model process. |
| View contiguity tradeoffs | Deferred | Audit copy nodes in an observed operator graph. |
| Peak RSS/VRAM reconciled against budget | Deferred | RSS is recorded above. Measure per-device allocations and wired memory for each tier and reconcile with weights, KV and activations. |

## 4. Decode algorithms

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| Greedy logits shortcuts | Deferred | Validate token selection and receipt parity with an isolated decode comparison. |
| Speculative decode | Not applicable | This adapter implements the official greedy verbatim path. |
| CTC blank-skip fast path | Not applicable | The checkpoint uses an autoregressive encoder-decoder. |
| Decode guard cost | Deferred | The shared seq2seq driver provides guards. Measure their isolated overhead. |

## 5. Frontend & IO

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| Mel/fbank frontend SIMD and parallelism | Deferred | The 16 kHz mono frontend ran end to end. Isolate its cost before claiming a frontend optimization. |
| Zero-copy audio path | Deferred | Review copies and resampling in shared audio preparation. |
| VAD/planner cost | Deferred | Default Cohere file transcription searches for a low-energy split beyond 35 s. Explicit segment modes use the shared planner. Measure each route on long audio. |

## 6. Platform-specific

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| Metal command batching and wired memory | Deferred | M1 placement was observed. Measure command batching and wired-memory usage under a fixed budget. |
| CPU thread sizing for P/E cores | Deferred | M1 CPU inference passed. Record thread placement and benchmark thread settings separately. |
| Accelerate/BLAS choice | Deferred | Benchmark the relevant stages with the same model and inputs. |

## 7. Backend coverage matrix

| Backend | Supported? | Golden-verified? | Utilization measured? | Justification + unlock plan if unsupported |
| --- | --- | --- | --- | --- |
| CPU | Yes | Yes | N/A | M1 CPU long-form checks include the selected Nano Q4_K. |
| Metal | Yes | Yes | Yes | M1 Metal placement was observed. The six measured packs ran the holdout and long-form fixture. |
| CUDA | Yes | Yes | Yes | Full and Nano Q4_K ran on T4 with full-device placement. The Nano official-slice replay matched. Extend coverage to the other tiers and the automatic whole-file route. |
| Vulkan | Yes | Yes | Yes | Full and Nano Q4_K ran on T4 with full-device placement. The Nano official-slice replay matched. Extend coverage to the other tiers and the automatic whole-file route. |
| HIP | No | No | No | The family inventory does not advertise HIP. Add the route and measure parity and placement before enabling it. |

## 8. Correctness & quality

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| WER vs FP16 across tiers | Supported | All six packs were scored on the same holdout. The selected Nano Q4_K and FP16 each had 49 word edits across 894 reference words. |
| Model ref alias parity | Supported | Installed Q4_K CLI and HTTP exercised the canonical model IDs, catalog aliases and both Q4 spellings. Tests rejected wrong-quant and wrong-model requests. |
| Long-audio golden and cross-backend parity | Deferred | M1 whole-file checks and T4 sliced replay passed within their scopes. Run the same default whole-file path on both T4 routes. |
| Official decode parameters | Supported | `cohere_v2` tests cover prompt order, auto-language, language hints and EOT. The pinned reference dumper exercises greedy verbatim decoding. |
| Long-audio degradation checked | Supported | The bilingual reference comparison covers a 69.35 s recording and records the limitations above. |

## 9. Resource limits & fail-closed

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| Max audio length / context budget and over-limit behavior | Deferred | The runtime pins a 512-token decoder context including prompt tokens. Exercise over-limit cancellation and truncation on each advertised backend. |
| Streaming first-token latency floor | Supported | The native-frame profile accumulates 800 ms. A replay first emitted a partial at 800 ms on the audio timeline. |
| KV growth rate | Supported | `cohere_v2/capacity.rs` derives self- and cross-attention KV demand from model shape and encoder frames. |
| Metal wired memory | Deferred | Capture wired allocations during a repeatable run. |
| Multi-session scaling | Deferred | Sequential serve smoke passed. Measure concurrent requests under admission and resource pressure. |
| Energy footprint | Deferred | Measure energy on Apple Silicon with a fixed corpus and comparable output. |

## 10. Engineering completeness

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| Real warm-up | Supported | The shared incremental driver transcribes one second of synthetic silence and verified packs reached serving state. |
| Reference dumper | Supported | `tooling/cohere-v2-reference-dumper/dump_golden.py` records token IDs, upstream text and digests. JFK was verified on the pinned checkpoints. |
| Registry / catalog / docs wired | Supported | The family inventory, model source rows and local import docs are wired. Catalog publication remains pending. Word timing uses the shared forced aligner and speaker labels use the external speaker pipeline. |
| Peer benchmark recorded | Supported | See paired results, methodology and artifact coverage above. Exact reproduction of the sampled corpora requires the corresponding file manifests. |

### Peer benchmark record

| Field | Value |
| --- | --- |
| Peer project and version | CrispASR v0.8.58 (`ce620b0c`) |
| Peer model and quant | Corresponding Full and Nano Q4_K GGUF |
| Test audio | The paired 28- and six-recording FLEURS sets described above. JFK and the bilingual fixture provide separate reproducible checks. |
| Machine | M1 Metal and Linux Tesla T4 CUDA/Vulkan, as listed above. |
| Peer numbers | First-result, warm-throughput and character edits are reported per model and device. Peer allocation peaks were not captured. |
| OpenASR numbers | The paired table records timing and accuracy. The RSS table covers all six packs on M1. T4 receipts established full-device Q4_K placement. |
