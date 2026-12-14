# Offline weight reuse

## Ownership

In a fresh service an offline slice worker encountering a busy exclusive owner waits for it. The pool will not create a second set of weights just to overlap slices of that recording. The key still includes the verified pack generation, execution lane and executor configuration. Different keys, separate processes and independent server sessions can require independent allocations. Existing idle instances can still be used.

The checkout belongs to its execution attempt through commit or rollback. Re-entering a claimed key from that attempt fails immediately to avoid waiting on its own pending return. Physical disposal still holds the original instance permit. Cancellation, allocation policy and server instance limits continue to apply.

A single owner can serialize model work while the audio pipeline overlaps other stages. [Cohere Transcribe 2](../model-audits/cohere-transcribe-v2.md) can also execute multiple decoder rows at once. Additional activations, KV rows, audio, scratch space and driver state can all increase the process peak.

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
