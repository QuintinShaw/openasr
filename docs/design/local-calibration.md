# Local device selection for short recordings

Run this check before installing a model. The plain command prints one suitable pack. The JSON report lists the alternatives, their estimated cost, available memory and the evidence behind each value.

```sh
openasr recommend --language zh
openasr recommend --model cohere-transcribe-2.0-nano --json
```

With an empty store, the human-readable `openasr list` command offers the same bounded starter pack as interactive transcription when it fits the memory and speed criteria. The download still requires consent. `openasr list --json` keeps its existing format. A language filter checks catalog coverage. It does not force a decoder language.

## Measure one installed pack

```sh
openasr recommend --calibrate --model cohere-transcribe-2.0-nano:q4
openasr recommend --model cohere-transcribe-2.0-nano:q4 --json
openasr transcribe clips/ --offline --model cohere-transcribe-2.0-nano:q4 -f json -o transcripts/
```

Choose an installed quantization to test that exact pack. Without a quantization, the check favors the recommended installed variant, then the smaller download. Without a model it favors the installed starter family first. Only available, public, non-experimental ASR packs with a permissive license and a matching catalog entry are eligible. The CLI uses the local verified or embedded catalog. It never downloads weights for a check.

The check uses the bundled JFK recording for English-capable models and the Mandarin recording for models supporting Chinese without English. It never needs a personal recording. It runs one local process at a time, with a 75-second timeout per device and a 25-second timeout for a secondary CPU comparison. The first decode includes loading. The warm rate uses the median of three subsequent decodes, or one if the first warm decode takes over 2.5 seconds. Each must produce the same nonempty text without a truncated decode.

The active model policy determines which devices and placements can participate. Each probe must match the verified pack digest, provider, device and placement. An ambiguous device is skipped. A failed calibration does not remove a saved preference. A full comparison evaluates devices in policy order. A later device takes precedence only if its estimated time is more than 5% lower than the current choice. A partial comparison preserves a valid complete comparison if available. Otherwise it keeps the default device order and can only adjust the file count for a measured primary device.

## Reading the results

RTF is processing seconds per audio second. An RTF of 0.2 means about 2 seconds for 10 seconds of similar speech once the model is resident. Cold start, silence, language, text length and long-form processing can change that substantially.

| JSON field | Meaning |
| --- | --- |
| `first_seconds` and `probe_seconds` | Time for the first decode in a fresh local probe and the duration of its input |
| `restart_seconds` | Time for the first decode in a second fresh process when the Windows Vulkan check succeeds |
| `rtf` | Warm serial RTF on a short bundled recording |
| `peak_rss_bytes` | Process peak resident memory or Windows peak working set, in bytes |
| `reference_dedicated_bytes` | Sampled peak dedicated GPU memory of the reference process |
| `dedicated_commit_bytes` | Highest sampled dedicated allocation tracked by the local OpenASR memory broker |
| `jobs` and `batch_rtf` | Suggested file window for eight similar clips and its measured warm rate on this device |
| `device_comparison_complete` | Whether the local comparison covered the current automatic device choices |
| `fits_memory` | Advisory fit under current budgets. A missing required measurement gives `null` unless another budget already fails |

A `measured` value comes from a local probe of the same pack. An `estimated` rate uses CPU interpolation or local measurements on other packs. A `reference` value comes from a short-audio run on the reference machine. `catalog` uses pack metadata where a provider-specific result is missing. `unknown` means there is no usable value.

The host budget takes the lower of the existing host recommendation budget and 90% of current available RAM when both are known. The host comparison uses the maximum of pack size, peak RSS and any known lower bound on host reservations. A discrete GPU also needs space within 90% of its reported available memory for the larger of the reference process peak for this pack and the local broker observation. Keep host and GPU figures separate. Adding Metal allocation size to process RSS can double-count unified memory. The broker is sampled every 10 ms. It excludes pending allocations and driver or library memory outside the broker. Both sampling and reference hardware limit the accuracy of these figures. Actual execution still checks resource admission.

## What changes after calibration

The recommendation describes one recording of the same length as the probe. A pack's preferred device determines its real-time speed category. The rate of a different device cannot override a complete local comparison. After a complete comparison the JSON field `eight_similar_files` shows the choice for eight such recordings. On a system with a discrete GPU, the CLI accounts for startup once per command. It subtracts the estimated warm decode time from the first decode, floors the difference at zero, then adds the processing time at the measured rate. A fast GPU can still lose to the CPU on a short clip. The unified-memory comparison uses warm rates because the first decode was a less reliable predictor there.

When Windows has multiple eligible routes including a discrete Vulkan GPU, the check can time one more decode on that GPU in a new process. The original device deadline still applies. It skips the extra check if less time remains than the first process took. The extra process must verify the same pack, device, placement and text. If it times out, the first comparison stands. If a memory observation is missing, the second timing cannot influence the choice. In a complete comparison with both timings, the CLI reports both and uses the second to estimate the next command. It keeps the higher observed memory requirements.

A single prepared recording can supply its own duration. For a folder the CLI approximates total time using the number of files and probe duration. It never opens later recordings to make this estimate. A file count limit constrains the group size independently of total work. For a manual limit, the comparison prices full groups and the final partial group separately. Each gets the rate measured at its exact size on that device, or the serial rate if that size has no accepted observation under the current memory budget. The executor still receives the requested limit.

For short native CLI transcription, a saved comparison can promote an already eligible automatic device. It cannot install or activate a backend, alter the selected pack, bypass a manual backend or change the available fallbacks. Choosing a different model or quantization requires the usual explicit action. Forecasts for other packs never change execution.

The CLI defaults to one file until a compatible local probe supports a larger group. The probe tries groups of 2, 4 and 8 within the executor limit. Before each pass it estimates whether the remaining work for that group will fit in 20 seconds including time already spent. A slow individual pass can exceed that estimate. The process timeout still applies.

The first use of each group size on a discrete Windows Vulkan device can take longer than a warm batch. If the initial load, serial measurements and a projected two-file test fit the first 20 seconds, this device gets a separate 20-second estimate for testing groups. Each size starts with a warmup. Its text, file count, time spent and peak memory count toward the checks. Only the following passes contribute to the warm rate.

The timed check compares a repeated clip and a second group that alternates English and Mandarin when supported. It checks admitted file count and every output against the serial text. Both timed groups must beat their own serial controls by more than 10%. The slower group's RTF must also improve on the serial reference by more than 10%. A candidate must stay within the serial peak plus the larger of 25% and 128 MiB, for both host RSS and tracked dedicated allocations where applicable. Failure to verify memory keeps the smaller group.

The CLI estimates a folder's cost in full groups and a remainder. Starting with serial execution, the CLI considers progressively larger measured groups. It switches only when the estimated time for the whole command drops by more than 10% on that device, including verification and any startup cost used in the device comparison. A smaller group that misses this threshold cannot rule out a larger one. A short folder can stay serial even when a warm batch is faster. Longer folders can amortize startup. Grouping can delay the first transcript because a group completes before its results are written. On each device, only measured widths that fit current memory contribute their measured rates. Both the recommendation and the file planner apply Core’s cold-start budget for weights, per-file workspaces and reserved headroom. A temporary limit leaves the saved measurements intact. To make the first transcript available earlier, the CLI starts with the smaller groups it already priced. For example, if 8 and 4 passed, 13 files can run as 1, 4 and 8. If only 8 passed, the first five run serially. Exact multiples still start with a full group. Input and output order stay the same. Automatic scheduling keeps the chosen device for these smaller groups. If a late resource check or an incompatible clip shortens an automatic group, that incomplete group runs serially.

The runtime rechecks available resources, input count, the verified pack and the actual route. An explicit `--jobs 1` requests serial files. Higher `--jobs` values set a ceiling of up to eight. The executor can split a group. The probe and file dispatcher use the same executor limit for every built-in ASR model. Exclusive runtimes can reuse weights while executing one inference at a time. Cohere Transcribe 2 and Nano can also share compatible decoder work. Grouping can change numerical results or delay the first file. See [file batch behavior](../AGENT_INTEGRATION.md#local-file-batches) and [memory measurements](offline-memory.md).

Preferences only apply to ordinary short recordings up to 30 seconds. Explicit pack paths, forced languages, custom segmentation, translation, diarization, adapters, subtitles, extra punctuation stages and benchmark runs keep their own behavior. The probe does not increase the number of simultaneous slices in a long recording. Server limits and Desktop preferences are independent.

## Local state

When a proposed preference would leave Auto's primary route and the requested concurrency unchanged, the CLI keeps the ordinary path without hashing the executable. A route change or an automatic batch requires the full executable and device fingerprint, the current policy and the verified pack. Calibration times this fingerprint on the local machine. The planner charges that cost once per command when comparing those choices, even if both the device and width change. Manual widths alone carry no such cost.

The CLI stores the pack ID and digest, a timestamp, a fingerprint and numerical measurements under `$OPENASR_HOME/calibration/`. It saves no recording, transcript or account identifier there. Use a local directory. On Windows, network shares cannot supply the pinned local-volume handle used by this cache. The CLI ignores expired, malformed, oversized and mismatched entries. It verifies device coverage again before reuse. Profiles expire after 30 days and are scoped to the executable, device inventory, host and relevant tuning options. Re-run the check after an update. To reset a preference, remove its local profile while no check is running.

## Forecast method

The [reference table](../../crates/openasr-cli/src/recommend_cli/short-audio.tsv) keys every observation by provider or CPU platform and the exact catalog pack SHA-256. Linux CPU points use 2, 4 and 8 available logical processors where all three are present. The `linux` group is the eight-processor reference. Between adjacent points, interpolate log RTF against log processor count. Outside the range, use the nearest endpoint. Keep the largest observed RSS and the largest recorded host reservation across these CPU points. CPU count alone cannot identify the machine's compute or memory speed.

For each local device, take the median of the ratios of measured warm RTF to the matching reference. Multiply a different pack's reference RTF by the square root of that ratio. This gives equal weight in log space to the original reference and a full adjustment. It reduces the influence of a model whose speed scales differently. Exact local measurements take precedence. Memory uses the observed peak directly. The comparisons below measure transfer error separately from scheduling.

The optional last column records a lower bound when a runtime reservation fails even though the measured RSS would fit. On a 3 GiB Linux host, Qwen3 ASR 1.7B Q4_K needed 175,038,464 bytes on top of 2,913,212,901 bytes already committed for its first file. The 3,088,251,365 byte minimum rules out that recommendation on this host. The same pack finished eight files at 4 GiB. Keep this bound separate from RSS and apply it only to the matching platform and pack digest.

## Reproducing the reference table

The 2026-12-14 snapshot covers 29 models and 78 packs (27 FP16, 27 Q8_0 and 24 Q4_K). Each pack has nine reference points. The 702 rows summarize 731 fresh processes across several development builds using ggml `a7ddcaa1`. The refresh replaced 355 observations. Four M1 entries kept their previous references because the repeat ran under memory pressure. A measurement on a forced diagnostic route does not enable that route for Auto. On the M1 the normal policy exposed 78 CPU choices and 74 Metal choices. The FP16 and Q8_0 variants of Moonshine Tiny and xASR zh-en remained CPU-only in that inventory.

| Group | Reference machine | Memory counter |
| --- | --- | --- |
| macos, metal | Apple M1 | Maximum process RSS from `/usr/bin/time -lp` |
| windows, hip, vulkan | Xeon E5-2698 v3 and Radeon RX 9060 XT | Peak working set and sampled WDDM process dedicated memory |
| linux-2, linux-4, linux | Linux x86-64 workers limited to 2, 4 or 8 logical CPUs | Maximum process RSS from `wait4` |
| cuda | Linux with a Tesla T4 | Process RSS high-water mark and sampled NVML process memory |

Build in release mode. Start without a saved preference. Verify the pack SHA-256 against the signed catalog. Use four numbered copies of [JFK](../../fixtures/jfk.wav) (11 s) in an otherwise empty directory. Use [the Mandarin clip](../../fixtures/zh_sample.wav) (18.1748125 s) for packs that cover Mandarin without English. Measure one provider at a time. For example, with this pack installed and an empty output directory, run

```sh
OPENASR_TIMING=1 OPENASR_GGML_BACKEND=cpu \
  openasr transcribe clips/ --offline --model whisper-tiny:q8 --jobs 1 \
  --language auto --no-punctuate -f json -o out/
```

Check the actual device and exclude retries or truncation. Require identical, nonempty text for all four copies. Divide the median interval between successive output writes by the clip duration. The first file primes the model. Some runs continued with four different English clips to check transfer. Count memory over the whole process. For repeat observations of a digest on one group, keep the median rate and the highest observed value of each memory counter. A new digest needs fresh measurements.

## Forecast errors on other workloads

### Cross-family check on five logical CPUs

On one Linux worker, use a fresh process for each of the 78 packs from all 15 ASR families. Pin the process to five logical CPUs, between the four- and eight-CPU reference points. Time four copies of the reference clip followed by the four English recordings in [table order](../model-audits/cohere-transcribe-v2-holdout.tsv). For Dolphin use the Mandarin reference and four Mandarin recordings instead. Measure speech RTF across the last four files and peak RSS across the entire process. Exclude this worker's results from the reference table.

| Estimate | Targets | Median absolute percentage error | p90 |
| --- | ---: | ---: | ---: |
| Reference RTF | 78 | 10.66% | 21.33% |
| RTF estimated from one other pack | 6,006 ordered pairs | 10.16% | 21.92% |
| Same pack's local RTF | 78 | 8.15% | 14.15% |
| Reference peak RSS | 78 | 0.29% | 2.18% |

The pairs reuse observations. Applying the full speed ratio from a different pack raised p90 error to 27.36%. With the earlier table from `0aaaa8c8`, the same runs had median and p90 RSS errors of 2.57% and 84.18%. The older numbers include weight copies that the new runtimes can avoid. After refreshing the references, the largest RSS underestimate on this workload was 3.68%. These short CPU recordings cannot establish peak memory on another host or for long audio. Keep runtime admission in place.

### Earlier device comparisons

The following experiments used the reference table before the weight-mapping changes. The CPU comparison used Q8_0 for `whisper-tiny`, `moonshine-tiny`, `sensevoice-small`, `xasr-zh-en`, `qwen3-asr-0.6b`, `parakeet-tdt-0.6b-v3`, `funasr-nano` and `cohere-transcribe-2.0-nano`, plus Q4_K for Cohere Transcribe 2 and Nano. The EPYC subset used the first five Q8_0 packs and Nano Q4_K. The GPU comparison added `firered-aed-l-v2:q8`.

After four JFK copies, time the four English [FLEURS clips](../model-audits/cohere-transcribe-v2-holdout.tsv) in table order. Divide their total elapsed time by their total duration. The table gives median / 90th-percentile absolute percentage error against this rate. Use the nearest rank for p90. Each target contributes one reference prediction and one prediction based on its own local JFK timing. The middle column covers every ordered pair of different packs, using one to estimate the other. Ten packs produce 90 such pairs. These pairs reuse observations.

| Test setting | Reference | One other local pack | Same local pack |
| --- | ---: | ---: | ---: |
| 5 logical CPUs, 10 packs | 14.7 / 16.7 | 10.4 / 18.7 | 2.9 / 10.1 |
| 7 logical CPUs, 10 packs | 15.7 / 23.1 | 10.4 / 21.6 | 4.4 / 6.7 |
| Separate Xeon VM, 2 logical CPUs, 10 packs | 56.7 / 72.7 | 34.5 / 61.6 | 9.0 / 33.2 |
| Separate EPYC 7B12 VM, 2 logical CPUs, 6 packs | 11.3 / 26.9 | 13.4 / 29.0 | 10.1 / 16.5 |
| T4 reference, L4 test, 11 packs | 16.7 / 40.4 | 16.7 / 51.8 | 14.4 / 46.3 |

The 5 and 7 CPU settings were held back after checking 3 and 6. Using the 8-CPU rate directly gave 38.3 / 46.3 and 22.1 / 31.6 respectively. CPU interpolation helped both. A full speed correction from another pack raised p90 to 72.1 on the Xeon and 34.9 on the EPYC. Even the smaller correction can hurt. On the L4 the median error for JFK itself fell from 27.7% to 13.5%, with no median gain on different speech. Treat a transferred rate as a planning estimate.

The peak RSS reference had median / p90 errors of 7.1 / 9.3% and 7.9 / 10.6% on the two separate CPU hosts. Dedicated GPU memory was less stable. On a separate repeat of seven HIP and eight Vulkan packs on the same card, p90 errors reached 50.9% and 58.6%. Actual device admission remains necessary.

## Device choice experiments

A development comparison used one run of the four-copy fixture to pick CPU or GPU for a separate fresh process. Measure the time through the first file and through all eight files in the sequence above. For each pack, divide the selected time by the better time for that pack and subtract one. The table shows the mean extra time in percent. These are exploratory, single-run comparisons with a 5% switching threshold.

| GPU and number of packs | One file, warm rate | One file, with startup | Eight files, warm rate | Eight files, with startup |
| --- | ---: | ---: | ---: | ---: |
| Metal, 10 | 12.5 | 20.7 | 0.2 | 0.0 |
| HIP, 7 | 168.7 | 0.0 | 35.5 | 0.0 |
| Vulkan, 8 | 33.4 | 2.2 | 10.7 | 0.8 |

The startup adjustment helped the discrete GPU comparisons. It increased the mean loss on the M1 for one file. An unusually slow first process can still overstate startup, particularly when subsequent processes reuse cached work.

## Check the selected route

For a separate end-to-end check, calibrate a locally installed pack and run each command in a fresh process. Use the same set of eligible backends throughout. For example, with at least eight short English and Mandarin recordings, use an empty output directory for each run. Use the file limit that the JSON report gives for each control device.

```sh
openasr recommend --calibrate --model cohere-transcribe-2.0-nano:q4 --json
openasr transcribe clips/ --offline --model cohere-transcribe-2.0-nano:q4 --language auto --no-punctuate -f json -o automatic/
```

Set `OPENASR_TIMING=1` to check the execution route. For each control, set `OPENASR_GGML_BACKEND` and pass the measured limit via `--jobs`. Keep the pack, inputs, order, language and output format identical. Compare the text of every file with the control on the chosen device. Time the whole command separately from the warm rate.

The test used the first 1 or 8 recordings of this sequence from the [holdout](../model-audits/cohere-transcribe-v2-holdout.tsv) for Nano Q4_K and Qwen3 ASR 0.6B Q4_K. For Nano the sequence also ran three times in one invocation (24 files). Whisper Tiny Q8_0 used only the four English recordings, repeated twice. Each single-file case ran three times. Each eight-file Nano case ran twice. Other cases ran once.

```text
en_us_0106 cmn_hans_cn_0020 en_us_0007 cmn_hans_cn_0267
en_us_0293 cmn_hans_cn_0022 en_us_0208 cmn_hans_cn_0161
```

All 195 automatic results matched their same-device controls exactly. Forced CPU and GPU outputs differed on 18 of those files. The automatic choice matched the faster of the two forced devices in 20 of 21 cases. The exception was one Qwen clip on the RX 9060 XT with HIP. Forced HIP took 7.50 seconds and CPU took 7.21 seconds. Each case is one combination of device pair, pack and file count.

The automatic command includes extra checks. Across the seven cases per device pair, its median elapsed time above the faster control was 0.03 seconds on M1, 0.37 seconds on Windows with Vulkan and 0.38 seconds with HIP. The largest gap was 1.95 seconds on the single 24-file Vulkan trial. Separate process timings include run-to-run variation.

On the RX 9060 XT the first Vulkan Nano decode took 8.78 seconds. A fresh process after the first run took 0.95 seconds for its first decode. The check selected four files at a time. The eight-file command took 3.87 seconds with automatic selection, 3.60 seconds with forced Vulkan and 5.18 seconds with forced CPU. These are local observations. They should not be used as a GPU preference on another machine.
