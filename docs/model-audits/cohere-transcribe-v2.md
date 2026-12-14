# Model release audit: cohere-transcribe-v2

## Shared decoder measurements, 2026-12-14

This follow-up covers Core only. The original 0.2.1 staging record below describes the catalog and evidence at that earlier point.

For one verified model generation on one execution lane within the same service, the pinned owner keeps a single weight binding. Concurrent slices of the same request can share a decoder step. They have separate positions, logits, completion state and KV rows. The encoder runs once per slice on the owner. Only a compatible group arriving during preparation can join. Different callers do not share decoder steps.

Serial decoding remains the default for this experiment. `OPENASR_SLICE_PIPELINE_WIDTH` requests up to eight independent slices for this executor. It can drop cross-slice prompt carry where enabled. Available memory, slice count and arrival order can reduce the actual group. A concurrent request uses FP16 KV, including its final short group. Serial cache precision is unchanged. Contexts, scratch space, per-slice state and driver allocations still consume memory.

### Peak memory in MiB

Compared the tree of `9338f595` against `93f4bcce` with ggml `a7ddcaa1`. Each discrete-GPU cell reports one process peak with installed packs. The M1 probe linked the release Core library, warmed it once and measured two consecutive long transcriptions. All width-eight rows below executed groups of eight and two. RTF is wall seconds per audio second after warmup, taking the median of the two long runs on M1. Use the timings to interpret the memory trade-off within a row.

| Device, pack | Counter | Earlier 2 | New 1 | New 2 | New 4 | New 8 | RTF 1 / 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Linux T4 CUDA, Full FP16 | NVML process | 8786 | 4458 | 4458 | 4458 | 4466 | 0.02485 / 0.02043 |
| Linux T4 CUDA, Nano Q4_K | NVML process | 1440 | 786 | 786 | 786 | 786 | 0.00665 / 0.00471 |
| Windows RX 9060 XT HIP, Full FP16 | WDDM dedicated | 9892 | 5274 | 5266 | 5406 | 5468 | 0.03712 / 0.03023 |
| Windows RX 9060 XT HIP, Nano Q4_K | WDDM dedicated | 2331 | 1527 | 1762 | 1521 | 2006 | 0.01013 / 0.00483 |
| Windows RX 9060 XT Vulkan, Full FP16 | WDDM dedicated | 8632 | 4372 | 4372 | 4433 | 4412 | 0.02445 / 0.02110 |
| Windows RX 9060 XT Vulkan, Nano Q4_K | WDDM dedicated | 1306 | 709 | 709 | 710 | 717 | 0.01935 / 0.01569 |
| M1 Metal, Full Q4_K | Metal resources | — | 1395 | 1395 | 1395 | 1395 | 0.05061 / 0.04700 |
| M1 Metal, Nano Q4_K | Metal resources | — | 632 | 632 | 632 | 632 | 0.01821 / 0.01389 |
| M1 CPU, Full Q4_K | Process RSS | — | 1613 | 1620 | 1684 | 1781 | 0.12252 / 0.11283 |
| M1 CPU, Nano Q4_K | Process RSS | — | 802 | 804 | 842 | 935 | 0.03965 / 0.03562 |

Compare columns within each row. Peaks are sampled and can miss brief allocations. WDDM measurements are per process at 25 ms intervals. HIP peaks vary between runs. Metal uses `MTLDevice.currentAllocatedSize`. Process physical footprint during the Full Q4_K Metal run rose from 141 to 278 MiB. Do not sum these unified-memory counters or interpret Metal resource bytes as wired memory. A dash means no matched baseline. These developer checks do not activate a Windows package.

### Reproduction and quality limits

Use the FLEURS test corpus linked below. Concatenate mono 16 kHz signed 16-bit PCM from the first four English [holdout rows](cohere-transcribe-v2-holdout.tsv) in order, followed by English test rows 110 and 300 (sentence IDs 1671 and 1852). Insert 8,000 zero samples between clips. Repeat the resulting 76.9 s clip four times without a gap. The resulting 307.6 s WAV has SHA-256 `0c2305a6221313757f601371283b322b2eafd43b525e19874bf267d655149328`.

With a verified pack installed and the target backend selected, run the following in fresh processes with widths 1, 2, 4 and 8 and a new output directory each time. Confirm the actual route, exclude retries, and check `stage=cohere_v2_decode_batch lanes=` in the timing log. The JFK file primes the process.

```sh
OPENASR_TIMING=1 OPENASR_SLICE_PIPELINE_WIDTH=8 \
  openasr transcribe fixtures/jfk.wav long-307.wav --offline \
  --model cohere-transcribe-2.0:fp16 --language auto --no-punctuate -f json -o out-8
```

The 56 individual holdout clips (640.9 s in 14 languages) retained the same normalized text at requested widths 1 and 8 in all six CUDA pack runs. These short clips run independently. The English 76.9 s fixture and an 89.52 s Mandarin fixture each exercised three decoder rows. The Mandarin fixture uses the four Mandarin holdout rows followed by test rows 709 and 562 (sentence IDs 1759 and 1972), with the same gaps. These longer fixtures reuse holdout audio and are scored separately. On CUDA the aggregate Nano Q4_K edit count stayed at 106/1059 reference characters despite one changed word, and Nano Q8_0 changed from 99 to 98 edits. On the RX 9060 XT (`33a38a5d`), Nano Q4_K rose from 99 to 103 edits on HIP and 99 to 104 on Vulkan. Both changed Arabic digits to equivalent Chinese number words. The HIP output also changed one homophone. A separate FP32 KV control still changed the digits on HIP. Numerical differences can affect whole tokens, so parallel and serial text may differ.

## Original Core 0.2.1 staging audit

| Field | Value |
| --- | --- |
| Family (`models-core.toml` `family`) | cohere-transcribe-v2 |
| Models covered | Cohere Transcribe 2 Full and Nano in FP16, Q8_0 and Q4_K |
| Auditor / date | OpenASR qualification record, 2026-12-11 |
| Core version + commit audited | Core 0.2.1 candidate `633bcf1bffc699ae57fec836309dcf53c83c8e7e`. The FP16 and Q8_0 packs were built at `0c109994767f196d52e7133eba2f4732e50aa42c`. |
| Bench hardware | Apple M1 iMac21,1 with 16 GB RAM on macOS 27.2.1. NVIDIA Tesla T4 (sm_75) on Linux x86_64 with driver 580.82.07. |

The private release candidate uses all six packs listed below. Each Q4_K pack was rebuilt from its pinned checkpoint, adding `openasr.build.commit`. The standard pack’s 1,282 tensors and the Nano pack’s 650 tensors kept the same names, shapes, types, order and payloads. The original Q4_K pack digests for the comparison runs are recorded below.

The staging catalog lists both models with `public:false`. For installation tests, a local development signature enabled these two entries in a preview catalog with the same pack identities. On M1 Metal, the selected Nano Q4_K still trails stock CrispASR in warm throughput. Public catalog promotion and release qualification remain pending.

### Packs and reproduction

| Checkpoint | Upstream revision | FP16 bytes | Q8_0 bytes | Q4_K bytes |
| --- | --- | ---: | ---: | ---: |
| [Full](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | `48365bd792a8542f8a833ee468c261106a9dc80d` | 4,255,182,432 | 2,485,464,672 | 1,202,465,664 |
| [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` | 886,304,032 | 512,011,552 | 402,058,176 |

Q8_0 is the recommended default. Candidate Q4_K SHA-256 digests are `2993966364a1c63b9fb8f45639ebe5ef0c349b2b96f817da6f3557f6669dfdc1` for Full and `4966a06aabb12f6323a9434b0906e1cbfaa6114ac59b319db07745d1daf7815b` for Nano. The earlier measured 1.20 GB Full Q4_K has SHA-256 `7787c7223a2264217ac0d9936e5ce7c3949c00e7dcd51024e891a521cfac750a`. The earlier measured 402 MB Nano Q4_K is a mixed-precision distribution pack with SHA-256 `c9c99590f6d7ed3e3e623b6f5f660b2c4a7fab15151fe3964ac92afaa12567ba`. The [local importer](../../crates/openasr-core/src/models/cohere_v2/README.md#import-a-local-checkpoint) uses stock quantization and does not reproduce the tuned Nano artifact.

Use the pinned upstream files and [reference dumper](../../tooling/cohere-v2-reference-dumper/dump_golden.py) with Transformers `5cae48904109d566abca842923786e7fd63fd16c`. Run `openasr transcribe fixtures/jfk.wav --model-pack <pack> --language auto --offline --format json` for the short-form check. Use `fixtures/longform_en_zh.wav` for default file segmentation. Reference runs use greedy verbatim decoding and automatic language selection. Compare normalized text with NFKC, case folding and alphanumeric filtering. These public fixtures support reproduction of the short-form and long-form checks. Corpus summaries below report their denominators. The 28-recording comparison uses all recordings in the pinned Cohere checkpoint’s `tests/samples.json`, ordered by sample ID. The [56-recording holdout manifest](cohere-transcribe-v2-holdout.tsv) gives source rows, WAV filenames, mirror IDs and verified SHA-256 digests. These recordings come from [Google FLEURS test](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) under CC BY 4.0, using the [pinned WAV mirror](https://huggingface.co/datasets/FluidInference/fleurs-full/tree/1cca811bb8ea4d370345f108f00518167040282c). The two sets have no WAV digest in common.

### Paired performance and accuracy

Each row shows **OpenASR / CrispASR v0.8.58 (`ce620b0c`)**. First result includes process startup. Warm throughput divides audio duration after the first file by processing time. Timings are medians of three trials with warm file caches. The M1 and Full T4 comparison used 28 FLEURS recordings in 14 languages and 4,147 normalized human-reference characters. Warm M1 audio totaled 478.38 s. The Nano T4 comparison used six recordings in six languages and 528 characters. Compare engines within a row.

| Model and backend | First result, s | Warm throughput, × real time | Human-reference character edits |
| --- | ---: | ---: | ---: |
| Full Q4_K, M1 Metal | 0.722 / 0.895 | 18.14 / 18.14 | 266 / 266 |
| Nano Q4_K, M1 Metal, final candidate | 0.342 / 0.362 | 47.25 / 55.95 | 294 / 286 |
| Full Q4_K, T4 CUDA | 1.055 / 1.329 | 61.18 / 43.52 | 274 / 274 |
| Full Q4_K, T4 Vulkan | 0.986 / 1.332 | 46.12 / 30.44 | 274 / 274 |
| Nano Q4_K, T4 CUDA, final candidate | 0.765 / 0.901 | 132.04 / 69.05 | 23 / 14 |
| Nano Q4_K, T4 Vulkan, final candidate | 0.583 / 0.786 | 90.03 / 48.19 | 20 / 13 |

For the earlier 1.20 GB Full Q4_K on T4, a separate three-trial comparison explicitly evicted the model file from the OS page cache. Page residency was 0% before each run. Median first-result time was 1.423 / 1.740 s on CUDA and 1.497 / 1.788 s on Vulkan (OpenASR / CrispASR). These cold-file numbers use the earlier tensor-identical Full pack. The final installed Nano Q4_K under the same cold-file condition returned its first transcript in 0.972 / 0.981 s on CUDA and 0.859 / 0.973 s on Vulkan (three-trial medians).

An independent Metal holdout used 56 FLEURS recordings, four per language, with 5,524 normalized human-reference characters. Word edits use 44 recordings with space-delimited references and 894 words. Full FP16, Q8_0 and Q4_K recorded 111, 111 and 112 character edits and 23, 23 and 24 word edits. Nano FP16, Q8_0 and the selected Q4_K recorded 189, 190 and 189 character edits. Nano FP16, Q8_0 and Q4_K recorded 49, 48 and 49 word edits. The selected Nano Q4_K matched official Nano FP16 on 50 of 56 recordings, with eight character edits against the official output.

The 69.35 s bilingual file split at 32.2 s and 63.2 s on M1 Metal. The six measured packs matched the respective official output after normalization. The Full official output omitted both Mandarin passages, so parity on this fixture does not establish bilingual accuracy. The selected Nano Q4_K matched the normalized official whole-file output on M1 CPU and Metal. On Linux T4, the final default Q8_0 and explicit Q4_K for both models ran the same complete file on CUDA and Vulkan. All eight combinations used the official segment boundaries and produced zero normalized character edits. Full matched the reference byte for byte on this fixture. Nano matched after normalization. Each run recorded the pack digest, CLI digest, physical GPU identity and actual backend. The qualification Linux build serialized shader generation under emulation. The inference source and shader inputs were unchanged.

| Model and backend | FP16 peak RSS, MiB | Q8_0 peak RSS, MiB | Q4_K peak RSS, MiB |
| --- | ---: | ---: | ---: |
| Full, M1 CPU | 4211.4 | 2523.7 | 1299.7 |
| Full, M1 Metal | 4124.7 | 2436.2 | 1213.7 |
| Nano, M1 CPU | 959.4 | 602.4 | 497.6 |
| Nano, M1 Metal | 898.2 | 541.1 | 435.8 |

RSS is the median peak across three fresh processes on the same 6.96 s fixture. It describes process memory. GPU allocation peaks and Metal wired memory still need measurement.

### Optimization decisions

On the 28-recording M1 set, the initial FP16 implementation delivered 12.61× real time for Full and 29.96× for Nano in a single trial. The later three-trial medians reached 15.01× and 35.53×. Weight reuse reduced the median cost of binding weights for a subsequent recording from 90.45 ms to 0.062 ms for Full and from 17.60 ms to 0.062 ms for Nano. The cumulative changes also included fused projections, FP16 Metal attention state and the stride-two frontend projection. The end-to-end comparison measures the combined effect.

Precision selection also used the complete 69.35 s bilingual fixture. The 251 MB Nano Q4_K and the peer’s stock Q4_K each differed from the official Nano output by 80 normalized character edits. The selected 402 MB package matched it. Among the 21 recorded file trials, the smallest tested pack with an exact normalized result was 402 MB. The independent 56-recording holdout above measures generalization beyond this fixture.

On the final Nano Q4_K, the M1 warm portion took 10.12 s. Stock CrispASR took 8.55 s with its 283.64 MB Q4_K pack. In a within-CrispASR control, replacing its corresponding late-encoder and decoder matrices with the higher-precision tensors used in the OpenASR release candidate took 9.66 s (49.50×, 291 human-reference character edits). Each value is the median of three interleaved runs. The 1.11 s increase in the peer runtime isolates the cost of the precision change on this corpus. The remaining 0.46 s spans differences in execution and pack layout. A separate Metal Q8_0 packed-load change produced 47.39× versus 47.25× and identical transcripts in all three trials. Its paired throughput improvement did not repeat in every trial, so the candidate retains the original kernel.

A second within-CrispASR experiment used the same precision-matched pack and changed only the Metal decoder’s four-token pipeline switch. Alternating the switch off and on over three paired trials changed the median warm time from 10.241 to 9.639 s, or 46.71× to 49.63×. All 28 transcripts matched in all six runs. The OpenASR implementation validates each device proposal through its shared decode policy. An asynchronous two-block implementation would need to preserve cancellation, KV state and validation when a proposal diverges. These measurements quantify the peer’s pipeline; OpenASR has no measurement for that design.

A separate encoder experiment kept projected audio on device across the encoder and cross-attention setup. With an exploratory 251 MB Nano Q4_K pack the two control runs reached 53.26× and 53.09×, while the combined graph reached 43.75× and 43.89× on the same recordings. All 28 transcripts remained identical. The candidate graph layout keeps these steps separate.

The six final artifacts passed the publisher’s staging identity check with a 40-hex build commit. On the 11 s JFK fixture, every tier matched its own FP16 reference across 22 normalized words. For the final Q4_K packages, M1 CPU / Metal real-time factors were 0.1687 / 0.0553 for Full and 0.0470 / 0.0210 for Nano (median of three sequential publisher runs, each best of three). Both Q4_K packages also matched the normalized official short and bilingual whole-file outputs on CPU and Metal.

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
| CPU | Yes | Yes | N/A | M1 CPU long-form checks include the selected Nano Q4_K. Windows x64 passed the Q8_0 and Q4_K checks below. |
| Metal | Yes | Yes | Yes | M1 Metal placement was observed. The six measured packs ran the holdout and long-form fixture. |
| CUDA | Yes | Yes | Yes | Full and Nano Q8_0 and Q4_K completed the default whole-file path on physical Tesla T4 with full-device placement and zero normalized edits. Final-build FP16 coverage on this backend remains open. |
| Vulkan | Yes | Yes | Yes | Full and Nano Q8_0 and Q4_K completed the default whole-file path on physical Tesla T4 with full-device placement and zero normalized edits. Final-build FP16 coverage on this backend remains open. |
| HIP | Core only | JFK only | Placement | On a Windows Radeon RX 9060 XT, Full and Nano in FP16, Q8_0 and Q4_K matched the normalized JFK reference. All observed compute nodes ran on ROCm (3,281 for Full and 1,657 for Nano). This isolated test does not qualify a release package or other GPU targets. |

On Windows Server 2025 x64 (AMD EPYC 9V45), an unsigned neutral archive built at `4dc064c5f` loaded its bundled CPU backend. Full and Nano in Q8_0 and Q4_K each matched the normalized JFK and 69.35 s references offline. All four long-form runs split at 32.2 s and 63.2 s. A second Windows runner used the same executable and a signed preview catalog. In four empty model stores, `openasr pull <model>` selected Q8_0 and `openasr pull <model>:q4` selected Q4_K. Each private Hugging Face download matched the catalog digest and produced the JFK reference offline. Windows GPU execution and FP16 remain unverified.

## 8. Correctness & quality

| Item | Status | Evidence or unlock condition |
| --- | --- | --- |
| WER vs FP16 across tiers | Supported | All six packs were scored on the same holdout. The selected Nano Q4_K and FP16 each had 49 word edits across 894 reference words. |
| Model ref alias parity | Supported | Installed Q4_K CLI and HTTP exercised the canonical model IDs, catalog aliases and both Q4 spellings. Tests rejected wrong-quant and wrong-model requests. |
| Long-audio golden and cross-backend parity | Supported | Default whole-file tests on M1 and physical T4 matched the pinned reference after normalization for Full/Nano Q8_0 and Q4_K. T4 receipts cover CUDA and Vulkan. |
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
| Peer benchmark recorded | Supported | See paired results, methodology and artifact coverage above. The checkpoint manifest and holdout TSV above identify the recordings. |

### Peer benchmark record

| Field | Value |
| --- | --- |
| Peer project and version | CrispASR v0.8.58 (`ce620b0c`) |
| Peer model and quant | Corresponding Full and Nano Q4_K GGUF |
| Test audio | The paired 28- and six-recording FLEURS sets described above. JFK and the bilingual fixture provide separate reproducible checks. |
| Machine | M1 Metal and Linux Tesla T4 CUDA/Vulkan, as listed above. |
| Peer numbers | First-result, warm-throughput and character edits are reported per model and device. Peer allocation peaks were not captured. |
| OpenASR numbers | The paired table records timing and accuracy. The RSS table covers all six packs on M1. T4 receipts established full-device Q4_K placement. |
