# Modelbench — resumable local experiments

Python 3.11+, standard library only. Run from the repository root. No install, daemon, implicit download, signing or release. Keep private inputs, trusted local plans and outputs outside public repos. Do not send credentials or user audio. Use only authorized devices, builds, model packs and test fixtures. This is an experiment aid, not the Core qualification gate.

## Short feedback loop

Use a dedicated directory per model and target. Pick an isolated measurement window. Start with one representative clip, one backend and one quant. `$OLD` and `$NEW` must be compatible Core binaries with `bench-suite` support, not arbitrary versions on PATH.

```sh
b=tooling/modelbench/bench.py
python3 "$b" quick "$work/ab.json" --model "$id" --device "$device_driver_threads" \
  --family "$family" --quant fp16 --backend cpu --pack "$pack" \
  --audio fixtures/jfk.wav --binary "$NEW" --baseline "$OLD" --runs 3
python3 "$b" run "$work/ab.json" --state results --resume
python3 "$b" summary "$work/ab.json" --state results --details
```

`quick` only creates a new plan. Omit `--baseline` for a single probe. Use `--reference FILE` for WER. Set actual thread and driver settings before running; `--device` records conditions, it does not configure the hardware. Plan-relative `results` is under `$work`. Changing only the candidate binary at the same path reruns just that job. Force a new baseline with `run ... --id baseline` **without** `--resume` after noise, device or comparability changes. Do not compare experiments performed under different conditions.

For diagnosis use a **separate** `quick` plan and state with `--profile`, or read existing logs offline:

```sh
python3 "$b" profile "$work"/*.log
```

Counters are per log, not additive. They may include different requests and cold/warm samples. `inference` is inclusive; a token build is nested inside the decoder loop. Empty counters mean no recognized instrumentation. Disable profiling for final measurement. [Probe protocol](PROBE.md) describes best-of-N vs median and the limits of backend claims.

## Diagnose offline

```sh
python3 "$b" profile "$work/warm.log" > "$work/timings.json"
python3 "$b" diagnose amdahl "$work/timings.json" --total-ms "$warm_ms" --stage "$stage"
python3 "$b" diagnose recipes
python3 "$b" diagnose race --budgets 0,1,2,4
python3 "$b" perf-gate fast --probe "$CAND" --model "$id" --pack "$pack" --wav "$short_wav" \
  --budgets 0,1,2,4 --skip-cancel --skip-concurrent --out "$work/race.json"
python3 "$b" diagnose race --budgets 0,1,2,4 --report "$work/race.json"
```

Amdahl bounds assume each selected stage becomes free while everything else stays fixed. `null` speedup means no finite upper bound. `--total-ms` and the selected counter must cover the same work; use one `profile` output record or a JSON object mapping stage names to milliseconds. For aggregate trace durations use `--metric sum_ms` and a matching aggregate total. Do not add nested counters or mix per-token medians with per-request totals.

`race` enumerates a small set of CPU thread budgets and reads one `fast` report; it does not launch probes. It retains the default as a fallback, excludes candidates with different transcripts or truncation, and prunes slower samples outside `--slack-pct`. This is a screening margin, not a noise estimate. Rerun retained budgets on an independent sample and use the full gate for delivery. Optionally pass `--wisdom FILE --device ID --graph-signature ID --build-fingerprint SHA256` on both calls to save and retrieve an advisory shortlist. Include relevant shapes, precision and scenario in the graph signature and use the candidate probe digest as the build fingerprint. Cache hints never suppress a run or qualify a candidate.

## Perf gate (scope contract, speed, RSS split, cancellation, mixed-budget concurrency)

First emit the dependency-aware verification contract shared by the primary agent and independent reviewer (`SKIPPED` when changes are isolated to one model family; `REQUIRED` with affected peer models when shared runtime or `nn/` modules change):

```sh
b=tooling/modelbench/bench.py
python3 "$b" perf-gate scope --repo . --base origin/main --out "$work/verification-contract.json"
```

Build the probe once (`cargo build --release -p openasr-core --example perf_gate_probe`), then run fail-early screening (`fast`) or interleaved AB/BA/AB delivery verification (`ship`, which includes built-in independent cold-peak and post-warmup reset warm-peak RSS checks via `--reset-hwm-after-warmup`; Linux resets `/proc/self/status` `VmHWM` natively while macOS/Windows report `supported=false` with a warning, and `--skip-rss-split` is available when comparing against legacy probe binaries) using request-level `--budgets` (unset `OPENASR_GGML_CPU_THREADS` so default and shared-owner routing stay intact):

```sh
python3 "$b" perf-gate fast --probe "$CAND" --baseline-probe "$BASE" \
  --model qwen3-asr-0.6b --pack "$pack" --wav "$wav30" --out "$work/fast.json"
python3 "$b" perf-gate ship --probe "$CAND" --baseline-probe "$BASE" \
  --model qwen3-asr-0.6b --pack "$pack" --wav "$wav30" \
  --topologies pinned:0-7,unpinned --budgets 0,8 --control-modes controlled,plain \
  --out "$work/ship.json"
```

For zero-speedup cross-model protection checks, pass `--protection-mode --aa-calibrate` (or reuse a same-host `--aa-report FILE`): continuous breaches within the empirical A/A noise floor exit `3` (`INCONCLUSIVE_WITHIN_AA_NOISE`) with a stop decision instead of triggering unbounded wave expansion, while hard constraints (truncation, isolation mismatches, cancel/recovery failures, transcript/WER/CER regressions) always exit `1` (`FAIL`).

Concurrent mixed-budget waves evaluate normal waves and cancel waves separately on per-wave makespan approximation (`max(engine_ms)` across surviving lanes in each wave, since the probe does not currently record a unified wave start-to-end wall clock; `<= +10%`), aggregate request median (`<= +10%`), per-lane median guard (`<= +100%` / `2.0x` baseline during model migration; strict `<= +10%` preserved under `--protection-mode`), and an independent extreme single-request tail guard (`<= +200%` or `<= +1000ms` delta vs baseline lane max), alongside strict cancellation response latency, recovery, wave lane-set integrity, isolation, and peak RSS bounds.

Omit `--baseline-probe` to capture a clean single-arm baseline (optionally interleaved with `--peer-cmd` and `--qa-manifest`). Fast and ship reports include `host_env` (OS release, kernel, glibc and `gcc --version`) for comparison context only; absent values do not change the verdict.

## Stage, run, inspect

- [`stage build` / `stage send`](STAGING.md): reuse builds by explicit inputs and conditions. Restore exact bytes against a pre-positioned authorized base at the target, or send missing chunks. Pin the expected digest. Set `--min-rate` and `--grace` according to the measured link and budget. Transfer receipts report payload bytes, not protocol overhead. Use approved remote wrappers only.
- [`run`](RUNNER.md): each job is an indivisible experiment group. Use one adapter invocation for interleaved repetitions. Give each candidate a unique descriptive ID, e.g. `linux.cpu.q4.short`. List matching job IDs in `peers`. Use `exact_output: true` for same-model parity, not different text normalization. A wrapper must verify actual backend, quality and fallback rules where required. Set `metrics` explicitly, and put throughput metrics in `higher_is_better`. Use `expected` to report a larger planned denominator; the tool cannot discover undeclared cases or missing competitors.
- `summary PLAN --state DIR [--json | --details]` never runs measurements. Coverage counts candidates with intact measured records, including older fingerprints; valid evidence also requires current fingerprints and required fields. Comparison requires every declared peer. Before measuring, set `conditions.tolerance_rel` by metric from independent variability evidence (fractions; zero means strict). Changes invalidate prior jobs. Performance gaps count adverse metric/peer pairs beyond those bounds; without a bound, adverse differences are **unrated**, not confirmed regressions. Never use speed tolerance to waive quality gates. A transcript digest change is separate. Recorded time sums current job durations, not project elapsed time. No current evidence means unknown or incomplete, never project approval.
- Optional local verification jobs: `check` is `Implementation`, `Quantization` or `Private delivery`. Supply actual evidence files and verifier code as `inputs`; require zero exit and a final `{"passed":true}` from the verifier. Do not use self-attestation. These jobs are outside coverage. Force fresh checks when external facts change; do not cache live visibility, signing or deployment actions. `summary ... --pr-json FILE --repo CHECKOUT` reads a local `gh pr view ... --json headRefOid,state,statusCheckRollup` snapshot. Use a fresh snapshot of the intended PR. CI is shown only for the clean matching PR head; a snapshot does not prove required approvals or target-branch integration.

## Aggregate coverage

```sh
python3 "$b" coverage --plan "$work/plan.json" --plan "$other/plan.json" --lane linux/cpu --json
python3 "$b" coverage --snapshot "$work/plan.json" "$work/summary.json" results --lane linux/cpu
```

Repeat `--plan` or `--snapshot PLAN SUMMARY STATE` to aggregate plans or snapshots; `STATE` is relative to the plan directory. Repeat `--lane` to select lanes; omit it for all lanes. `--json` emits JSON.

Set top-level `model` and `"matrix": {"target":"rc1"}`. Use `OS/backend/quant/workload` as the candidate ID, e.g. `linux/cpu/q4/short`. For existing IDs use `"matrix": {"target":"rc1","cases":{"candidate":"linux/cpu/q4/short"}}` instead, mapping all candidates but not peers or checks. The 81 cases are `fp16`, `q8`, `q4` × `short`, `long`, `batch` × `macos/{cpu,metal}`, `linux/{cpu,cuda,vulkan}`, `windows/{cpu,vulkan,hip,cuda}`. Use one candidate per case; keep repetitions inside the job.

Use a common `target` only after verifying model version, pack set and protocol. This label does not prove identity. Top-level `matrix` does not change runner fingerprints; adding it requires a new summary on the original host, not relabeling old measurements as new ones. Supply only current, verified snapshots. Duplicate cases are not resolved by taking the latest, and the same job fingerprint cannot stand for two scenarios, even after a rerun.

Generate each snapshot with `summary PLAN --state STATE --json` on the original host. Keep the plan byte-for-byte. Offline checks use the trusted summary, records and logs, not the original binaries or inputs. `covered` counts distinct declarations; `valid` counts intact, unambiguous candidates (null before measurement). Missing declared peers are separate. `unpaired` means no peers were declared, not that no comparison is required.

Exit `0` means structural coverage only; `1` reports missing, duplicate or invalid cases or missing declared peer evidence; `2` indicates invalid inputs, mixed models or targets, or a plan/summary mismatch. Review regressions, output changes, undeclared competitors and actual device placement separately. This is not qualification.

## Hand off measurements without rerunning them

A `quick` probe is for exploration. Before a formal run, match each planned case and reference to the [qualification evidence](../../docs/model-audits/README.md) you need. Record the build, pack and input identities, actual device, driver, execution conditions and measurement boundaries. Check one result for actual placement and fallback, quality, resource metrics and a distinct measurement log before scaling out. A requested backend or a transcript digest alone cannot supply these facts.

Before releasing the machine, inspect the plan on the original host with its inputs still in place. For the example above, use a fresh output path:

```sh
python3 "$b" summary "$work/ab.json" --state results --json > "$work/summary.json"
```

Check `pending`, `pending_retests` and `unjudged` against the intended cases and peers. Preserve the plan, snapshot, relevant `record`, `stdout`, `stderr`, failure history and separate measurement evidence privately. Verify file digests after transfer. Recomputing on another host can mark records stale; the snapshot describes the original run, not eligibility for reuse on the new host. Reuse matching evidence, not the summary as a qualification result.

Run local tests with `python3 -B -m unittest discover -s tooling/modelbench`.
