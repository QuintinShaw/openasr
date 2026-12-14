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

The active model policy determines which devices and placements can participate. Each probe must match the verified pack digest, provider, device and placement. An ambiguous device is skipped. Failure of a probe leaves saved preferences untouched. A full comparison evaluates devices in policy order. A later device takes precedence only if its estimated time is more than 5% lower than the current choice. A partial comparison preserves a valid complete comparison if available. Otherwise it keeps the default device order and can only adjust the file count for a measured primary device.

## Reading the results

RTF is processing seconds per audio second. An RTF of 0.2 means about 2 seconds for 10 seconds of similar speech once the model is resident. Cold start, silence, language, text length and long-form processing can change that substantially.

| JSON field | Meaning |
| --- | --- |
| `first_seconds` and `probe_seconds` | Time for the first decode in a fresh local probe and the duration of its input |
| `rtf` | Warm serial RTF on a short bundled recording |
| `peak_rss_bytes` | Process peak resident memory or Windows peak working set, in bytes |
| `reference_dedicated_bytes` | Sampled peak dedicated GPU memory of the reference process |
| `dedicated_commit_bytes` | Highest sampled dedicated allocation tracked by the local OpenASR memory broker |
| `jobs` and `batch_rtf` | Largest recommended file window and the corresponding measured warm rate for this device |
| `device_comparison_complete` | Whether the local comparison covered the current automatic device choices |
| `fits_memory` | Advisory fit under current budgets. A missing required measurement gives `null` unless another budget already fails |

A `measured` value comes from a local probe of the same pack. An `estimated` rate uses CPU interpolation or local measurements on other packs. A `reference` value comes from a short-audio run on the reference machine. `catalog` uses pack metadata where a provider-specific result is missing. `unknown` means there is no usable value.

The host budget takes the lower of the existing host recommendation budget and 90% of current available RAM when both are known. The host comparison covers the greater of pack size and peak RSS. A discrete GPU also needs space within 90% of its reported available memory for the larger of the reference process peak for this pack and the local broker observation. Keep host and GPU figures separate. Adding Metal allocation size to process RSS can double-count unified memory. The broker is sampled every 10 ms. It excludes pending allocations and driver or library memory outside the broker. Both sampling and reference hardware limit the accuracy of these figures. Actual execution still checks resource admission.

## What changes after calibration

The recommendation describes one recording of the same length as the probe. A pack's preferred device determines its real-time speed category. The rate of a different device cannot override a complete local comparison. After a complete comparison the JSON field `eight_similar_files` shows the choice for eight such recordings. On a system with a discrete GPU, the CLI accounts for startup once per command. It subtracts the estimated warm decode time from the first decode, floors the difference at zero, then adds the processing time at the measured rate. A fast GPU can still lose to the CPU on a short clip. The unified-memory comparison uses warm rates because the first decode was a less reliable predictor there.

A single prepared recording can supply its own duration. For a folder the CLI approximates total time using the number of files and probe duration. It never opens later recordings to make this estimate. A file count limit constrains the group size independently of total work. For a manual limit that does not match an accepted batch size, Auto uses the serial rate on that device to compare routes. The executor still receives the requested limit.

For short native CLI transcription, a saved comparison can promote an already eligible automatic device. It cannot install or activate a backend, alter the selected pack, bypass a manual backend or change the available fallbacks. Choosing a different model or quantization requires the usual explicit action. Forecasts for other packs never change execution.

The CLI defaults to one file until a compatible local probe supports a larger group. The probe tries 2, 4 and 8 files within the executor limit and a projected 20-second test budget per device. It compares a repeated clip and a second group that alternates English and Mandarin when supported. It checks admitted file count and every output against the serial text. The slower group must improve RTF by more than 10% over the current choice. A candidate must stay within the serial peak plus the larger of 25% and 128 MiB, for both host RSS and tracked dedicated allocations where applicable. Failure to verify memory keeps the smaller group.

The runtime rechecks available resources, input count, the verified pack and the actual route. An explicit `--jobs 1` requests serial files. Higher `--jobs` values set a ceiling of up to eight. The executor can split a group. Some models share resident weights while executing one inference at a time. Cohere Transcribe 2 and Nano also share compatible decoder work. Grouping can change numerical results or delay the first file. See [file batch behavior](../AGENT_INTEGRATION.md#local-file-batches) and [memory measurements](offline-memory.md).

Preferences only apply to ordinary short recordings up to 30 seconds. Explicit pack paths, forced languages, custom segmentation, translation, diarization, adapters, subtitles, extra punctuation stages and benchmark runs keep their own behavior. The probe does not increase the number of simultaneous slices in a long recording. Server limits and Desktop preferences are independent.

## Local state

The CLI stores the pack ID and digest, a timestamp, a fingerprint and numerical measurements under `$OPENASR_HOME/calibration/`. It saves no recording, transcript or account identifier there. Use a local directory. On Windows, network shares cannot supply the pinned local-volume handle used by this cache. The CLI ignores expired, malformed, oversized and mismatched entries. It verifies device coverage again before reuse. Profiles expire after 30 days and are scoped to the executable, device inventory, host and relevant tuning options. Re-run the check after an update. To reset a preference, remove its local profile while no check is running.

## Forecast method

The [reference table](../../crates/openasr-cli/src/recommend_cli/short-audio.tsv) keys every observation by provider or CPU platform and the exact catalog pack SHA-256. Linux CPU points use 2, 4 and 8 available logical processors where all three are present. The `linux` group is the eight-processor reference. Between adjacent points, interpolate log RTF against log processor count. Outside the range, use the nearest endpoint. Keep the largest observed RSS. CPU count alone cannot identify the machine's compute or memory speed.

For each local device, take the median of the ratios of measured warm RTF to the matching reference. Multiply a different pack's reference RTF by the square root of that ratio. This gives equal weight in log space to the original reference and a full adjustment. It reduces the influence of a model whose speed scales differently. Exact local measurements take precedence. Memory uses the observed peak directly. The following comparisons measure transfer error separately from scheduling.
