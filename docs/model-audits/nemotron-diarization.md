# Model release audit: nemotron-diarization

> **Policy.** Should-support items MUST be `Supported`; anything else requires a
> detailed justification and an explicit unlock condition. This form ships with
> the model release. A family without a completed form does not enter the
> release flow: `tooling/publish-model/scripts/_manifest.py --public` fails
> closed on a missing or half-filled form.

| Field | Value |
| --- | --- |
| Family (`models-core.toml` `family`) | nemotron-diarization |
| Models covered | nemotron-3-diarization, optional FP16 capability pack for Core 0.2.5. |
| Auditor / date | Core integration review, 2026-12-19 |
| Core version + commit audited | Core 0.2.4 base b14f7115 plus the optional file diarizer in #515. |
| Bench hardware | Apple M1, 16 GB unified memory, macOS 27.2.1. Linux Tesla T4, driver 580.82.07, CUDA 13.0. Windows RX 9060 XT and RTX 3060. |

## 1. Graph & scheduling

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| Graph reuse / persistent session (no per-request graph rebuild) | Supported | One prepared graph per pinned actor. Reuses matching (new, history) lengths and rebuilds on a different length or a poisoned session. The final short chunk can evict the steady-state shape. |
| Op fusion opportunities reviewed (norm+matmul, QKV, rope, ...) | Supported | Packed QKV views, rotary query and key, Metal flash attention and joint eight-speaker projection. Preserve an independent sigmoid per channel. |
| Offline [architecture ablation](../design/offline-memory.md#compare-execution-strategies). Identify the bottleneck. Compare serial, existing windows and one change at a time. Cite the runs, retained strategy, rejected options and maintenance cost | Deferred | Compare the offline schedule below with alternate profiles before changing the checkpoint defaults. Extra right context and history affect speaker identity, so lower latency alone is insufficient. |
| Server batching and independent session limits | Deferred | A single recording depends on its preceding cache. Keep serialized actor calls and request-owned history until simultaneous-recording stress and throughput tests justify batching. |
| Encode-decode pipelining | Not applicable | There is no autoregressive decoder. The classifier consumes the encoder states directly. |
| Arena / gallocr reuse across steps (no per-step allocator churn) | Supported | The prepared step reuses buffers across full blocks and equal-sized inputs. History travels through explicit inputs, independent of actor lifetime. |

## 2. Precision & quantization

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| KV cache quantization | Not applicable | The retained values are pre-encoder embeddings and eight scores per speaker-cache frame. No decoder KV cache. |
| Activation precision policy chosen deliberately (f32 vs f16) | Supported | Use float activations for layer normalization and sigmoid, native GGML matmul precision and a half-precision temporal kernel. Check threshold flips against Transformers float32. |
| Keep-quantized matmul (native Q blocks bound, no load-time dequant; RAM orders q4 < q8 < fp16) | Supported | The Q8_0 test pack binds quantized matrices through the GGML weight context. Only the mel filter bank and silence vector need host copies. |
| Quant tiers complete (q4_k / q8_0 / fp16) | Deferred | FP16 remains the default. Q8_0 uses the pinned NVIDIA export as a separate distribution candidate. The matrix binding rejects BF16, so conversion uses it only as a source. Require measured quality, speed and placement per backend before adding another tier. |

## 3. Memory & data movement

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| mmap weight loading | Deferred | Bind a verified immutable snapshot, with construction memory charged before loading. Consider direct mapping only with equivalent replacement protection and peak-memory evidence. |
| Resident pool reuse across requests (weights stay resident) | Supported | NativeExecutionServices owns content- and lane-keyed pinned actors. A changed content ID cannot reuse an earlier binding. |
| View contiguity tradeoffs audited (`cont`/copy nodes justified) | Supported | Use strided QKV views. Materialize transposed time-major activations for convolution and restore contiguous frame-major rows before subpixel expansion. |
| Peak RSS/VRAM per shipped quant measured (quiet host) and reconciled against the weights+KV+activations budget; unexplained excess blocks release; catalog RAM requirement matches the measured peak | Deferred | See measured process memory below. A unified-memory RSS measurement cannot isolate device allocations. Device-specific allocation and utilization remain unqualified. Do not infer GPU memory requirements from the CPU peak. |

## 4. Decode algorithms

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| Greedy logits shortcuts (argmax path skips needless softmax/sort work) | Not applicable | Every channel must survive a possible overlap. No token sampling or argmax. |
| Speculative decode: per-family verdict recorded (do it, defer it, or dead) | Not applicable | No token generation. |
| CTC blank-skip fast path (CTC families; otherwise Not applicable) | Not applicable | Independent speaker activity classifier, no CTC blank. |
| Decode guards are zero-cost on the hot path (degenerate-loop guard etc.) | Not applicable | No decode loop. Abort checks run between chunks and at request boundaries. |

## 5. Frontend & IO

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| Mel/fbank frontend SIMD + parallelized | Deferred | Use the shared real FFT and up to four disjoint frame ranges within the resolved thread budget. Serial and parallel scores were byte-identical on the first clip. Evaluate explicit SIMD for sparse mel only if profiling warrants it. |
| Zero-copy audio path (no avoidable resample/copy hops) | Supported | Reuse immutable 16 kHz mono PCM. Pre-emphasis reads the predecessor at block boundaries and does not clone the recording. |
| VAD cost measured and accounted | Not applicable | Pure Sortformer does not run VAD. ASR-specific preprocessing is separate. |

## 6. Platform-specific

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| Metal command batching + wired memory budget respected | Deferred | The Metal runner submits one graph per block under shared admission. Two concurrent Metal processes reproduced the single-process scores. Same-process server concurrency is unqualified. |
| CPU thread pool sized for P/E cores | Supported | Uses the shared encoder-prelude threading policy. Four threads for peer comparisons. |
| Accelerate/BLAS used where it wins | Supported | On macOS only, the CPU scheduler and contiguous attention products reduced the 60 s CPU pass from about 3.93 s to 0.83 s. Keep GPU execution direct. |

## 7. Backend coverage matrix
| Backend | Supported? | Golden-verified? | Utilization measured? | Justification + unlock plan if unsupported |
| --- | --- | --- | --- | --- |
| CPU | Yes | Local differential | Not sampled | CPU model test, see the measurement section. |
| Metal | Yes | Local differential | Pending placement audit | M1 graph, compare eight channels before thresholding. |
| CUDA | Linux and Windows | T4 and RTX 3060 differential | Not sampled | See the signed Windows backend tests below. |
| Vulkan | Linux and Windows | T4 and RX 9060 XT differential | Not sampled | No coverage claim for other drivers. |
| HIP | Windows | RX 9060 XT differential | Not sampled | Native diarizer tested. See the forced-alignment measurements below. |

## 8. Correctness & quality

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| WER vs fp16 measured for every shipped quant tier | Not applicable | No text output. Evaluate DER and overlap, with downstream text attributed separately. |
| Model ref alias forms resolve identically everywhere (bare family / `family:canonical` / every `quant_tag_cases.json` alias accepted by CLI and server match logic; covered by the catalog-wide alias matrix test) | Deferred | Run the catalog-wide quant alias matrix against the signed candidate. No extra pack aliases are defined. |
| Golden coverage includes long audio AND a cross-backend parity fixture | Deferred | Replay tests cover full chunks and a short tail. Require long-recording hardware comparisons before promoting a default. |
| Official decode parameters honored (suppression, stop tokens, upstream reference settings) | Supported | Match Transformers offline chunking, strict per-channel threshold and valid frame count. See cache and mel replay tests. |
| Long-audio degradation checked (repetition, drift, truncation) | Deferred | Global DER measured for two full recordings. All four Mac combinations preserved speech after 40 s of silence through the last complete frame. Require broader late-speaker coverage before promotion. |

## 9. Resource limits & fail-closed

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| Max audio length / context budget derived and over-limit behavior fails closed | Supported | 340 new encoder frames plus 40 lookahead, 264 speaker cache and 40 FIFO. Bound graph length to 684. Reserve growing turn capacity separately through attribution. |
| Streaming first-token latency floor documented (chunk accumulation math; streaming families, otherwise Not applicable) | Not applicable | The segmenter emits no tokens. In joint streaming mode, 32 encoder steps (2.56 s) use four steps (320 ms) of lookahead. An utterance boundary drains pending audio immediately for final attribution. |
| KV growth rate per audio second known | Not applicable | No decoder cache. Speaker state is bounded independently of duration. |
| Metal wired-memory profile captured | Deferred | See the concurrent host samples below. System wired pages cannot isolate per-request GPU memory. |
| Offline measurements per tested device and quant. Record actual file widths and joint operations, weight reuse through a partial last window, first result, end-to-end and warm RTF, peak RAM and VRAM, text and timestamp differences, WER/CER and truncation | Deferred | Record separate model and full transcription measurements before release. WER is a downstream ASR metric. |
| Automatic selection. Compare the saved choice and actual dispatch on held-out audio. Verify the serial fallback when measurements or memory headroom are missing | Not applicable | Explicit choice only. Existing Auto preference stays on its original providers. |
| Multi-session scaling behavior known (server concurrency) | Deferred | Actor invocation is serialized. Measure sustained simultaneous recordings and cancellation before raising capacity. |
| Energy footprint noted (battery-relevant platforms) | Deferred | Collect device power measurements on a quiet battery-powered host before recommending a battery default. |

## 10. Engineering completeness

| Item | Status | Justification / evidence (+ unlock condition if not Supported) |
| --- | --- | --- |
| `warm_up` is a real implementation, not a stub | Not applicable | The file auxiliary has no decoder warm-up hook. First inference builds the actual requested shape. |
| Reference dumper exists for this family | Supported | The ignored offline_differential test exports frame probabilities. replay_reference_history verifies the cache using Transformers classifier outputs. |
| Registry / catalog / docs wired (MODEL_ONBOARDING checklist done) | Deferred | The optional capability pack uses a pinned HF revision and a signed catalog. Live deployment is verified separately. |
| Peer benchmark recorded (table below, all fields) | Deferred | See preliminary numbers below. Full peer parity on all devices remains unverified. No speed or memory superiority claim. |

### Peer benchmark record
| Field | Value |
| --- | --- |
| Peer project (name + commit or version) | NVIDIA Transformers implementation and audio.cpp |
| Peer model + quant build | NVIDIA Nemotron-3-Diarization 52a43267 and audio-cpp BF16 647d39fe. |
| Peer program version | Transformers 5.27.1, PyTorch 2.16.0 and audio.cpp 25e6834a. |
| Test audio (file, duration, language) | AliMeeting Mandarin, first channel. R8005 at 0 and 600 s, R8009 at 0 s. Each excerpt is 60 s. |
| Machine (chip, RAM, OS) | M1 with 16 GB unified memory, macOS 27.2.1. |
| Peer numbers (RTF / peak memory / utilization) | Transformers CPU 0.826 s (RTF 0.0138) and MPS 0.272 s (RTF 0.00453) on the first excerpt (warm median). Whole-process peak RSS across the three excerpts 859 and 897 MiB respectively. Utilization unmeasured. |
| OpenASR numbers (RTF / peak memory / utilization) | FP16, first excerpt, median of five warm passes. CPU 0.7913 s (RTF 0.0132), Metal 0.2714 s (0.00452). Process RSS about 400 MiB for each. Device utilization unmeasured. |

### Local measurements

Use the [offline harness](../../tooling/nemotron/README.md) with the first
channel of [AliMeeting](https://huggingface.co/datasets/argmaxinc/ali-meetings/tree/67b7506f0db35d211aca5d0fae7ff946439f1bea)
and the [forced-alignment RTTMs](https://github.com/nttcslab-sp/diar-forced-alignment/tree/9527b7c64846fb38316a610f32e9d3466bd6d8b7).
Score complete 10 ms frames including overlap, zero collar and one global
speaker permutation per file. R8005_M8009_MS802 has four speakers and
R8009_M8021_MS810 has two. The excerpts come from the same meetings.
Do not pool them with the full files or extrapolate to a corpus.

Four CPU threads requested. Short time is the median across three clip
medians after one initial pass (five repeats for Core and Transformers,
three for audio.cpp). Short DER weights by reference speaker time (212.38 s).
Full files show the second pass only, seconds and DER. Times exclude model
load. Core includes features, inference, history and timeline assembly.
Transformers includes processing and postprocessing. audio.cpp uses its
request wall timer. Model sources and process boundaries differ. Peak RSS
is process-wide on the short runs and is not a GPU allocation measurement.

| Implementation | Short s | Short DER | RSS MiB | R8005 (1776.99 s) | R8009 (2008.40 s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenASR CPU FP16 | 0.7913 | 19.093% | 400.2 | 24.86 s / 19.015% | 27.16 s / 7.054% |
| OpenASR Metal FP16 | 0.2713 | 19.103% | 400.2 | 8.43 s / 18.999% | 9.54 s / 7.075% |
| OpenASR CPU Q8_0 | 0.7647 | 19.027% | 251.1 | 25.98 s / 18.954% | 26.35 s / 7.089% |
| OpenASR Metal Q8_0 | 0.2776 | 19.023% | 229.5 | 8.77 s / 19.013% | 9.95 s / 7.109% |
| Transformers CPU FP32 | 0.8356 | 19.103% | 859.2 | 27.23 s / 18.996% | 30.89 s / 7.054% |
| Transformers MPS FP16 | 0.2719 | 19.131% | 896.5 | 8.72 s / 19.041% | 10.89 s / 7.233% |
| audio.cpp CPU Q8_0 | 1.5061 | 19.319% | 262.8 | 50.02 s / 19.163% | 54.13 s / 7.111% |
| audio.cpp Metal Q8_0 | 0.5568 | 18.957% | 254.4 | 18.25 s / 19.031% | 20.32 s / 7.103% |
| audio.cpp Metal BF16 | 0.5502 | 19.074% | 432.6 | 16.95 s / 19.047% | 19.89 s / 7.064% |

The existing segmentation 3.0 plus ReDimNet CPU path scored 38.605% on the
three excerpts. Its single-pass file harness includes extra I/O and is not a
warm speed baseline. FP16 was faster on both full files than Transformers
on the corresponding device. Short Metal times were close. CPU Q8_0 had
the lowest pooled DER among the four Core variants on the full files.
Small differences change direction by recording. No universal non-regression
claim follows from these samples. The two Q8_0 sources are independently
quantized. Keep automatic routing unchanged.

The BF16 GGUF passed a structural experiment but the current matrix binding
rejects BF16. Preflight now rejects this output. An approximate GELU changed
1,824 channel decisions against the four-speaker reference versus 1,819 for
the exact formulation, without a consistent timing advantage. Keep exact GELU.

### Linux GPU checks

On Tesla T4, the provider assertion bound CUDA0 and Vulkan0. Both passed
the cancellation and recording-isolation test with FP16. FP16 and Q8_0
on each backend produced byte-identical probabilities between the debug
and optimized test builds on the first 60 s. These were local file tests,
not a qualification of a Windows acceleration package.

For the following single-clip diagnostic, the GGML libraries were built
with CMake Release. Core tests, rustfft and realfft used opt-level 3. Other
Rust dependencies retained the test profile. Exclude pack load from inference
and keep the first pass separate from the four warm passes. The absolute
load cost here includes unoptimized verification and is not a release estimate.
The reference used Transformers 5.24.1 and PyTorch 2.14.1+cu130 on the same
device. The first minute contains substantial overlap. See the full-file
comparison in [the integration PR](https://github.com/QuintinShaw/openasr/pull/515).

| T4, R8005 first minute | Load s | First s | Warm median s | DER |
| --- | ---: | ---: | ---: | ---: |
| CUDA FP16 | 23.38 | 0.217 | 0.113 | 29.518% |
| CUDA Q8_0 | 11.02 | 0.289 | 0.125 | 32.190% |
| Vulkan FP16 | 20.36 | 7.393 | 0.119 | 29.850% |
| Vulkan Q8_0 | 10.58 | 1.932 | 0.142 | 30.182% |
| Transformers CUDA FP16 | Not timed | 2.649 | 0.156 | 30.957% |

The CUDA Q8_0 result regressed on this excerpt. Only FP16 is in scope.
Cold start and dedicated GPU memory remain separate from warm results. No backend or model default changes here.

### Distribution build

Core `13287792` produced a 199,016,736-byte FP16 pack. All 360 tensors
match the benchmark pack in name, shape, dtype and bytes. For 1,776.99 s
of audio the M1 first passes took 25.589 s on CPU and 8.718 s on Metal.
Process RSS peaked at 522,076,160 and 638,746,624 bytes respectively,
including the test harness and PCM. Two simultaneous Metal processes
returned byte-identical score arrays to the single Metal reference.
Three system samples showed 295,747 to 339,411 wired pages during
startup. Neither these counts nor RSS establish dedicated GPU allocation
or performance parity. This pack is opt-in and does not change defaults.

### Windows file diarization

Revision `3fac7a99` used the verified 0.2.3 acceleration packs. CPU, Vulkan
and HIP on the RX 9060 XT host and CUDA on the RTX 3060 host each passed
17 checks per precision. Each provider reproduced its own first-minute
scores across processes. See [#515](https://github.com/QuintinShaw/openasr/pull/515)
for per-provider results.

| RTX 3060, driver 610.47 | Three clips, warm median (s) | Short pooled DER | Full meetings, warm (s) | Full pooled DER | Peak working set (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 0.0766 | 18.599% | 2.495 / 2.742 | 14.654% | 658.9 |
| Q8_0 | 0.0814 | 19.399% | 2.597 / 2.929 | 14.694% | 671.1 |

Use the median of three warm runs per clip and one warm run per full
meeting. Load time is excluded. Working set samples at 100 ms intervals
measure process memory. GPU memory parity remains unverified. X-ASR Q8
returned two speakers and matched CPU text with CUDA requested and with
automatic routing on the HIP host. This check does not compare turn edges.

### Forced alignment with anonymous speakers on Windows

On a Radeon RX 9060 XT, HIP runs Nemotron on the GPU. Qwen3 ForcedAligner
uses the GPU for its audio encoder and the CPU for its decoder and logits.
This hybrid placement also applies when automatic selection chooses HIP.
The original full-pack binding measurements use X-ASR Q8, the Q4_K aligner, a 45.15 s two-reader clip and
four CPU threads. Each row starts a fresh server. Cold is the first HTTP
request and warm is the median of the following three. Memory columns
report peak process working set and sampled dedicated GPU memory in MiB.

| Route | Nemotron | Cold (s) | Warm (s) | Working set | GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Auto before HIP alignment | Q8_0 | 34.34 | 21.57 | 1,825 | 929 |
| Auto | Q8_0 | 24.49 | 15.30 | 1,488 | 2,472 |
| HIP | Q8_0 | 24.37 | 15.26 | 1,487 | 2,471 |
| Vulkan | Q8_0 | 21.51 | 15.64 | 1,179 | 1,422 |
| Auto | FP16 | 25.80 | 15.84 | 1,489 | 2,396 |
| HIP | FP16 | 25.21 | 15.99 | 1,489 | 2,560 |
| Vulkan | FP16 | 36.82 | 16.22 | 1,252 | 1,422 |

All 24 requests preserved the four speaker turns (00/01/00/01) and
their timestamps. HIP and Auto matched the original Auto text. Vulkan
matched its own baseline, which differed from Auto by one punctuation
mark. A separate alignment-only check matched all 105 word spans across
CPU, Auto and HIP. These timings include transcription and diarization
and depend on the host and cache state. The faster Auto route used
about 1.5 GiB more dedicated GPU memory on the Q8_0 run.

#### HIP encoder-only weight binding

The HIP alignment stage now copies only `audio.*` weights to the GPU.
The Q4_K pack contains about 725 MiB of tensors, including 325 MiB for
the audio encoder. The decoder and output layers still use the original
CPU mapping. The pack size reported in binding logs covers the entire
file and cannot measure a device allocation.

Retesting the same two routes with the setup above gave the following
results. Each row includes one first request and three warm requests.

| Route | Nemotron | Cold (s) | Warm (s) | Working set (MiB) | GPU (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Auto | Q8_0 | 24.32 | 14.97 | 1,403 | 2,086 |
| HIP | FP16 | 25.55 | 15.51 | 1,404 | 2,174 |

The sampled GPU peaks fell by about 385 MiB on both routes. All eight
responses matched the baseline text, speaker turns and timestamps.
Forced HIP alignment alone matched all 105 CPU word spans. The FP16
first request took 0.34 s longer in this run. These small timing
differences do not establish a general latency improvement.

In a separate five-request Auto Q8_0 run, sampled dedicated GPU memory
about 30 seconds after the final request fell from 2,278 to 2,056 MiB.
The new peaks held at 2,086 MiB from requests two through five. Process
counters cannot distinguish active buffers from memory retained by the
runtime or driver.

## Known dead ends (do not re-litigate)
| Dead end | Verdict / evidence | Date |
| --- | --- | --- |
| Raw transcript spans as the primary DER reference | Silence inside spans changes the score substantially. Use one forced-alignment version for every candidate. | 2026-12-18 |
