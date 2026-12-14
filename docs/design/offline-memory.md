# Offline weight reuse

## Ownership

In a fresh service an offline slice worker encountering a busy exclusive owner waits for it. The pool will not create a second set of weights just to overlap slices of that recording. The key still includes the verified pack generation, execution lane and executor configuration. Different keys, separate processes and independent server sessions can require independent allocations. Existing idle instances can still be used.

The checkout belongs to its execution attempt through commit or rollback. Re-entering a claimed key from that attempt fails immediately to avoid waiting on its own pending return. Physical disposal still holds the original instance permit. Cancellation, allocation policy and server instance limits continue to apply.

A single owner can serialize model work while the audio pipeline overlaps other stages. [Cohere Transcribe 2](../model-audits/cohere-transcribe-v2.md) can also execute multiple decoder rows at once. Additional activations, KV rows, audio, scratch space and driver state can all increase the process peak.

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
