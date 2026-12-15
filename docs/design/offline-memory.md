# Offline weight reuse

## Ownership

In a fresh service, offline file and slice workers wait for a busy exclusive owner of the same key. The pool will not create a second set of weights just to overlap those requests. The key still includes the verified pack generation, execution lane and executor configuration. Different keys, separate processes and independent server sessions can require independent allocations. Existing idle instances can still be used.

The checkout belongs to its execution attempt through commit or rollback. Re-entering a claimed key from that attempt fails immediately to avoid waiting on its own pending return. Physical disposal still holds the original instance permit. Cancellation, allocation policy and server instance limits continue to apply.

A single owner can serialize model work while the audio pipeline overlaps other stages. [Cohere Transcribe 2](../model-audits/cohere-transcribe-v2.md) can also execute multiple decoder rows at once. Additional activations, KV rows, audio, scratch space and driver state can all increase the process peak.

### Verify what the weights occupy

Set `OPENASR_TIMING=1` to inspect local diagnostic events. The pinned pool reports `stage=actor_checkout` with the worker name and its process-local thread ID. Repeated checkouts of the same worker and thread identify a reused actor. This also covers Dolphin and X-ASR, which use their own weight storage. A model can have separate actors for different stages. Count distinct IDs per stage within one process. A new ID can indicate a replacement after eviction, so the cumulative count alone cannot tell you how many copies were live together.

A new pack-wide ggml context reports `stage=weight_binding`. A `DeviceCopied` binding has a backend allocation. A `HostImported` binding refers to an open mapping. Two stages can have different thread-affine contexts and still use the same pages. On a broker-managed host import, check `stage=weight_residency` for the incremental mapping charge. A second live use of that mapping adds zero. An unsuccessful import can release its reservation and fall back to a copy. Check the resulting binding as well as the reservation.

A later file can activate the same mapping while an idle actor still owns it. Admission pins that live SystemMemory lease until the handoff finishes. A forecast that has not yet become a binding only covers the original reservation cohort. Reopening the path creates a separate mapping, even for identical content. Device copies, conversions and workspaces keep their own charges. To check this distinction, run two files with the same verified pack and a host budget large enough for one binding plus its workspace, but too small for a second binding.

These events do not count session buffers, tensor conversions, driver storage or every model-specific arena. Compare them with process and device peaks for the same inputs. Independent requests, streaming sessions and server concurrency retain their own limits. Setting the server session limit to eight does not make a decoder process eight rows together.

Whisper keeps compatible FP16 and quantized tensor ranges in the verified source mapping. A prepared runtime that retains such ranges also keys on the open file identity. Typed FP16 views require native little-endian layout and alignment. Conversions and transposes that need storage use owned buffers and their own memory estimate. Models can use the same reader and ownership checks without depending on Whisper.

## How a file window is sized

A CLI command or one call to `NativeBackend::transcribe_batch_items` can span multiple windows of up to eight short recordings each. Core pins the prepared audio, checks that the open pack generation and request options match, and asks the selected executor for its offline policy. The windows preserve file order. A file worker cannot also run a parallel slice pipeline.

| Executor policy | Decoder memory | File execution |
| --- | --- | --- |
| Serial | One request | Default for unknown and public compatibility executors |
| Pooled | Each clip's own length | An exclusive actor can serve multiple files in turn |
| CapacityKeyed | Stable short-clip envelope | Different lengths can reuse an actor whose key includes decoder capacity |
| SharedDecoder | Common shape and independent rows | Only this policy can count one weight binding for a whole group |

A stable envelope bounds allocation. Each recording keeps its own sample count and attention mask. The same ceiling applies to serial files, partial windows and an explicit `--segment-mode off`. Active long-form processing uses its configured chunk limit. Subtitle and speaker requests retain serial execution. When forced alignment is necessary, Core unloads idle ASR owners before starting the aligner to leave room for its weights. The next file can need a fresh ASR binding. New built-ins use pooled execution by default. [The onboarding checks](../MODEL_ONBOARDING.md#ci-gate-k2--every-ggml-executor-family-is-checked) cover the actor pool and capacity-sensitive keys.

The window estimate leaves 512 MiB free and budgets at least 256 MiB per worker. The pooled policies charge at least the mapped pack size per worker because different actor keys may need separate bindings. A shared decoder charges the pack once unless the same service has an idle owner for that content and execution lane. A cache hit at planning time grants no permission to allocate. If the owner is gone at checkout, admission runs again.

The estimate uses the tighter available budget for RAM and device memory. On unified memory the same physical memory can back both. Missing host data, or missing device data on a dedicated route, keeps the window at one. The single request still goes through the normal memory checks. Driver allocations and the operating system can change the observed peak.

With `OPENASR_TIMING=1`, compare the ceiling in `stage=offline_window`, files dispatched in `stage=file_window`, and actual decoder rows in `stage=cohere_v2_decode_batch`. A window of eight files can still have a decoder width of one. Measure throughput separately.

## Compare execution strategies

Use the [family audit](../model-audits/TEMPLATE.md) to record a decision for
each distinct execution path. Pick representative packs and check another
size or quant when it changes the kernel, memory layout or execution plan.

1. Pin the commit, compiler flags, pack digest, hardware, driver, backend,
   ordered audio IDs and decoding options. Start with `--jobs 1`, then run
   the current file window and change one thing per candidate. Include
   unequal lengths and a partial last window. Keep the long-audio chunk
   limit fixed. Compare one process at a time on an otherwise idle device.
2. Measure where time goes before choosing a candidate. For autoregressive
   decoders, try joint token steps with independent KV rows. For an LLM
   decoder, separate prefill from generation and measure active-slot refill.
   For CTC, time the encoder, output projection and frame reduction. For
   transducers, separate encoding from predictor and joint steps. For a
   hybrid decoder, measure first-pass search and rescoring separately.
   A stage already batched within one file may gain little across files.
3. Record actual group sizes at the operator or decoder, as well as file
   windows, retries and fallback. Check owner and binding lifetimes as above.
   Compare peak process RSS and dedicated device memory in MiB. On unified
   memory report the shared footprint separately to avoid double counting.
   Check order, cancellation, per-file errors, independent state and reuse
   after the last partial group.
4. Compare each output to serial, including text, timestamps, blanks and
   truncation flags. Report WER or CER against the same labeled references
   and investigate every difference. A matching transcript on a tiny sample
   cannot establish general accuracy. For timing, alternate run order and
   report medians of repeated trials, time to first result, end-to-end RTF
   (wall seconds divided by total audio seconds) and warm throughput over
   the same remaining files. Keep pack downloads outside the timed command.
5. Use `openasr recommend --model <id>:<quant> --calibrate --json` on the
   installed pack. Start a fresh CLI process, transcribe held-out files
   without forcing a device or job count, and compare the choice with actual
   dispatch. Check uncalibrated and memory-constrained behavior. Only retain
   a faster path when the gain is reproducible, output quality and memory
   checks pass, and it justifies the additional maintenance. Record rejected
   candidates, the reason and what evidence would change the decision.

### Verification on the 2026-12-14 catalog

The 78 public ASR packs used three policies. The trace showed 35 pooled, 37 capacity-keyed and six shared-decoder packs. Only the six Cohere Transcribe 2 and Nano packs combined decoder rows. A larger file window alone does not imply a throughput gain.

On Linux CPU, 41 packs spanning all 15 families ran 17 files each with a limit of eight, leaving a one-file tail. The 1,015 actor checkouts used one thread ID per worker stage within each process. All 697 outputs matched the runs before adding the checkout trace. This checks reuse across windows, including the tail. It does not establish constant workspace size.

For the long-recording check, compare the same input and chunk limit with the source at `0aaaa8c8`. All 78 packs matched the baseline JSON at each of the two chunk limits (one and two). Changing the limit changed the transcript for 35 packs on both builds. Keep the chunk limit fixed when comparing revisions.

## Masked attention rows

The original Cohere Transcribe decoder can reuse a fixed-size attention graph across tokens. The last block may include unwritten positions. Masking a score cannot make a NaN in its key or value finite. When the planner enables graph reuse, the decoder initializes each self-attention key and value once per arena, before prefill. All sequence slots share the same 64 KiB source block for checked uploads. Cancellation during initialization discards that arena. A fresh graph only reads its written prefix.

To check this path, run several short recordings through the same process with `cohere-transcribe-03-2026:q8_0` and `--jobs 1`. Compare the last recording with a fresh process on the same backend. Include a shorter recording after a longer one. The decoder tests also cover NaN-filled slots, loaded weights, a partial last block and cancellation.

## Long recording comparison, 2026-12-14

The table compares the build of #478 at `93f4bcce` with `6138e45f`, both using ggml `a7ddcaa1`. Each row uses the named Q8_0 pack, one fresh process per width. Memory is sampled peak per-process dedicated GPU memory in MiB on a Linux Tesla T4. RTF is seconds spent on the second file per second of audio. Each observation is a single run. The times illustrate trade-offs and have no significance threshold.

| Model | Old 2 | New 1 | New 2 | RTF old 2 | RTF new 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-asr-0.6b | 3140 | 1812 | 1812 | 0.03905 | 0.03993 |
| parakeet-tdt-0.6b-v3 | 2082 | 1158 | 1158 | 0.01588 | 0.01059 |
| whisper-tiny | 344 | 252 | 250 | 0.01108 | 0.01043 |
| moonshine-tiny | 362 | 248 | 248 | 0.01248 | 0.00832 |
| sensevoice-small | 682 | 410 | 410 | 0.00720 | 0.00762 |
| funasr-nano | 2872 | 1502 | 1502 | 0.04530 | 0.02940 |
| xasr-zh-en | 516 | 316 | 316 | 0.03381 | 0.05029 |
| cohere-transcribe-03-2026 | 6236 | 3264 | 3264 | 0.01754 | 0.01528 |
| firered-aed-l-v2 | 3020 | 1604 | 1604 | 0.02816 | 0.02483 |

Both output texts matched exactly before and after at width two for all nine rows. Changing the width can independently change prompt carry and text. Whisper Tiny and Qwen differed between serial and width two in this sample. Do not force long recordings into concurrent slices based on a short-file benchmark.

On M1, the same Qwen comparison at width two reduced maximum process RSS from 3098 to 2141 MiB on CPU (RTF 0.19313 to 0.15800) and from 1928 to 1495 MiB on Metal (RTF 0.24403 to 0.30187). Metal serial RTF was 0.39288. Process RSS on unified memory does not measure dedicated VRAM.

## Reproduce

Build both revisions in release mode for the same backend. Install the same verified pack in both test homes. Use the first 76.9 s English sequence in the [Cohere audit](../model-audits/cohere-transcribe-v2.md#reproduction-and-quality-limits), before repetition. Its WAV SHA-256 is `da3701d98ceabc82903cd069da8b691af8199b1490151a74ee2a7d2c8bc4a21e`. Prime each process with the repository JFK recording. For example, on a CUDA build with no competing GPU workloads, run the following with a fresh output directory for each case.

```sh
OPENASR_TIMING=1 OPENASR_SLICE_PIPELINE_WIDTH=2 \
  openasr transcribe fixtures/jfk.wav long-en.wav --offline \
  --model qwen3-asr-0.6b:q8_0 --language auto --no-punctuate \
  --segment-mode fixed --chunk-seconds 18 --segment-overlap-seconds 0 \
  -f json -o out-new-2
```

Check the selected device, all per-file results and the absence of retries or truncation. Divide the interval between completed output writes by 76.9 for the RTF. Sample NVML process usage over the entire run on CUDA, or use `/usr/bin/time -lp` on macOS. Compare within a model and counter. A sampled peak may miss very short allocations.

## Independent files, 2026-12-14

The following runs use the file dispatch code at `5a744dec` with ggml `a7ddcaa1`. For each installed pack, copy the public JFK recording eight times with unique names. Follow these with the individual [56 holdout recordings](../model-audits/cohere-transcribe-v2-holdout.tsv) in table order. Give all 64 files unique, sortable names. Run this example once with each file limit, on the same backend and with a new output directory per run.

```sh
OPENASR_TIMING=1 openasr transcribe clips/ --offline --jobs 8 \
  --model cohere-transcribe-2.0:fp16 --language auto --no-punctuate -f json -o out-jobs8
```

Confirm the actual device, decoder row counts, absence of retries and completeness of each result. Eight is a requested limit. For example, some Vulkan Nano windows split into smaller groups. RTF divides the interval between writes 8 and 64 by 640.9 audio seconds. It excludes startup and warmup. The memory columns include the full process lifetime in MiB, using NVML on T4, WDDM dedicated bytes on Windows and maximum process RSS on M1. These are single runs per configuration, with a different counter on each platform.

| Hardware | Cohere Transcribe 2 | RTF 1 / 8 | Peak 1 / 8 | Changed clips | Character edits 1 / 8 | Word edits 1 / 8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T4 CUDA | Full FP16 | 0.03650 / 0.02878 | 4414 / 4434 | 0 | 111 / 111 | 23 / 23 |
| T4 CUDA | Full Q8_0 | 0.01981 / 0.01460 | 2730 / 2750 | 0 | 111 / 111 | 23 / 23 |
| T4 CUDA | Full Q4_K | 0.01838 / 0.01404 | 1506 / 1526 | 1 | 112 / 110 | 24 / 24 |
| T4 CUDA | Nano FP16 | 0.01579 / 0.01006 | 1204 / 1202 | 0 | 189 / 189 | 49 / 49 |
| T4 CUDA | Nano Q8_0 | 0.01090 / 0.00725 | 848 / 848 | 1 | 187 / 188 | 47 / 47 |
| T4 CUDA | Nano Q4_K | 0.01077 / 0.00673 | 742 / 742 | 2 | 190 / 189 | 48 / 48 |
| RX 9060 XT Vulkan | Full FP16 | 0.04429 / 0.02165 | 4337 / 4429 | 0 | 111 / 111 | 23 / 23 |
| RX 9060 XT Vulkan | Nano Q4_K | 0.03401 / 0.02269 | 672 / 705 | 0 | 189 / 189 | 48 / 48 |
| RX 9060 XT HIP | Full FP16 | 0.05386 / 0.04226 | 5267 / 5429 | 0 | 111 / 111 | 23 / 23 |
| RX 9060 XT HIP | Nano Q4_K | 0.01437 / 0.00682 | 1486 / 1637 | 1 | 189 / 190 | 48 / 48 |
| M1 Metal | Full Q4_K | 0.05728 / 0.05227 | 1291 / 1417 | 1 | 112 / 110 | 24 / 24 |
| M1 Metal | Nano Q4_K | 0.02305 / 0.01637 | 516 / 612 | 0 | 189 / 189 | 49 / 49 |
| M1 CPU | Full Q4_K | 0.15771 / 0.16588 | 1549 / 1688 | 0 | 112 / 112 | 24 / 24 |
| M1 CPU | Nano Q4_K | 0.04833 / 0.04834 | 739 / 843 | 0 | 190 / 190 | 48 / 48 |

Changed clips compare serial and concurrent text after Unicode NFKC normalization, case folding and keeping alphanumeric characters. Edits are summed per file against the references. Character counts cover all 5,524 reference characters. Word counts use 894 reference words, omitting Chinese, Japanese and Vietnamese. Split on whitespace before normalizing each word and discard empty words. Very small changes on this set cannot establish population-level equivalence.

An earlier run of the HIP Full FP16 workload at `09e121c1` measured 5267 / 5358 MiB. The difference between runs illustrates why a fixed peak increase cannot be guaranteed. Larger groups can delay the first result. For M1 CPU Full Q4_K the first output took 2.38 s at one and 13.78 s at eight. Use the serial file limit for latency-sensitive work.
