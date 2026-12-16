# Local batches and devices

Use the executable that printed this guide. Keep `OPENASR_OFFLINE=1` for
discovery and local work. Use `openasr list --json` and `openasr show MODEL_ID --json`
to check the installed reference, supported languages and any version floor.

## Several files

For files sharing a model and options, use one process and a fresh output
directory. Use separate output directories for files with the same name.
An output collision stops the whole command before transcription, including
with `--continue-on-error`. Keep the inputs intact and split the command.

```sh
openasr transcribe "/audio/a.wav" "/audio/b.wav" --model MODEL:QUANT --offline -f verbose_json -o "/results/run-1" --continue-on-error
```

Omit `--continue-on-error` to stop at the first failure. A partial run exits
nonzero. Inspect each requested output, keep successes and retry only the
failed inputs after diagnosing them. Report missing text, any `truncated`
segments and timing limits per file. Use `openasr skill workflows` for
subtitles, alignment and live capture.

Omit `--jobs` for Auto. Files run serially until local calibration for this
pack and device shows a worthwhile gain. A short batch may stay serial
when verifying the saved choice costs more than it saves. Auto can use a
smaller measured group or run individual files first to make the first
transcript available sooner. A full group still finishes together.
Use `--jobs 1` when the first result matters more than total time.
Values 2–8 cap eligible
short-file work. Keep the batch in one process to share model weights.
The cap does not imply that many simultaneous decoders.

## Choosing a device

```sh
openasr recommend --model MODEL:QUANT --json
openasr recommend --language zh --json
```

The first command narrows the report to the intended pack. Use the second
with the recording's language when asked to choose a model. Inspect
`recommendation`, `installed`, `fits_memory`, `provider` and `jobs`. Distinguish
`rtf_source` and `rss_source` values. Only `measured` represents this machine.
RTF is processing seconds per second of audio. Report a missing value as
unknown. A recommendation alone cannot prove which device ran a recording.

When the user wants a local benchmark or tuning, run
`openasr recommend --model MODEL:QUANT --calibrate --json` with an installed
pack. This measures bundled audio and saves preferences. Check
`device_comparison_complete`, batch timings and memory before claiming a
speedup. For a folder, `eight_similar_files` is an estimate for eight short
clips. Actual grouping depends on input count and available memory.
Preserve explicit device and concurrency choices.

## Optional Windows x64 GPU plugin

1. Run `openasr backend status --json`. A `neutral_dynamic` Windows x64 host
   can install optional plugins. On other builds use `openasr doctor` to see
   built-in devices. Keep Desktop's live engine and the CLI's saved selection
   distinct.
2. Use the first entry in `recommended_providers` unless the user chose a
   different provider. Keep an explicit CPU choice. An empty or absent list
   means there is no recommendation. For example, for `cuda`, run
   `openasr backend plan cuda --json`. With approval to refresh metadata,
   clear offline mode only for
   `openasr backend plan cuda --refresh --json` and check the new plan.
3. If `local_trial_model_missing` is true, offer a separate model install
   and request a new plan afterwards. Never pull a model implicitly.
   For `blocked`, a missing `plan_id` or a failed command, stop and report
   the reason. A published DLL may still lack approval for this target or
   driver. Never edit activation records or load an arbitrary DLL.
   `discovery_required` needs a runtime to identify the device.
   `verification_required` needs local verification. Compatibility remains
   unconfirmed in both cases.
4. Tell the user the provider, target if known, estimated missing
   `required_download_size_bytes` including shared runtime and plugin, and
   any remaining checks. Retries can use extra data. Get authorization for
   the download and separately respect whether the user wants to switch.
   Use the exact current `plan_id` from the reviewed plan.

   ```sh
   openasr backend install cuda --plan-id PLAN_ID --json
   ```

   If `local_trial_allowed` is true, explain that the first check runs the
   same bundled sample offline on CPU and GPU with an installed ASR model.
   Request consent even when the download size is zero. Only after consent,
   append `--allow-local-verification` to the exact install command.

   Clear offline mode only for an approved download. Append `--enable` to
   that same command only when switching was requested. A changed plan needs
   review again. Installation alone leaves the current selection unchanged.
5. A local pass is specific to the plugin, adapter and driver. If the
   dedicated backend fails, check for an already enabled Vulkan fallback.
   A new Vulkan download needs its own reviewed plan. Keep CPU available.
   A failed check does not authorize a switch.
6. After enabling, run `openasr backend status --json` and `openasr doctor`
   in new processes and transcribe the requested file. Report the observed
   device separately from the saved selection. For an explicitly requested
   rollback, `openasr backend disable` clears the optional CLI selection
   and preserves downloaded files.
