# Local experiment runner

Use Python 3.11+ and a **trusted local** UTF-8 JSON plan. Each job runs one
external command, without a shell. Put the entire cold start and all warm
repetitions in that invocation. The runner never splits or merges samples.
The tool or adapter owns measurement and must print one JSON object on its
last stdout line. Earlier stdout and all stderr are retained as logs.

```json
{
  "model": "example",
  "metrics": ["rtf", "peak_rss_bytes"],
  "conditions": {"device": "host-a:cpu", "threads": 4, "protocol": "cold+5"},
  "jobs": [
    {
      "id": "candidate",
      "peers": ["reference"],
      "argv": ["./candidate-adapter", "sample.wav"],
      "inputs": ["sample.wav", "candidate.weights", "candidate.config"],
      "timeout_s": 900
    },
    {
      "id": "reference",
      "argv": ["./reference-adapter", "sample.wav"],
      "inputs": ["sample.wav", "reference.weights", "reference.config"]
    }
  ]
}
```

```sh
python3 runner.py run plans/local.json --state evidence
python3 runner.py run plans/local.json --state evidence --resume
python3 runner.py run plans/local.json --state evidence --id candidate
```

The example uses `plans/evidence`. Relative state, inputs and command paths
are relative to the plan directory, also the child working directory. A bare
program name falls back to PATH; prefer explicit paths. Jobs inherit the
process environment. Conditions are identity metadata, not settings: configure
the actual tools, isolated homes, devices and environments separately.

- Use unique nonempty string IDs. Repeat `--id` to select multiple groups;
  they run once each in plan order. Unknown IDs abort before launch. Without
  `--resume` every selected group runs again, archiving its previous evidence.
- Timeout is per job (`timeout_s`, positive seconds, default 3600). Exit 0
  means all selected groups succeeded or were reused; 1 indicates job errors
  (other groups still run); 2 indicates usage, plan or state setup errors.
  Nonzero tool exits, timeouts and malformed results never count as success.
  Timeout kills the POSIX process group or requests a Windows tree kill via
  `taskkill`. Do not use detached processes. Check for survivors after crashes.
- One local writer per state directory. This is not a machine-wide resource
  lock. Reserve the device separately. Use private, dedicated state: logs may
  contain sensitive output. No sandbox, trust verification or remote dispatch.

## Reuse and inspection

Each ID has its own SHA-256-named directory containing `stdout`, `stderr`
and an atomically replaced `record` (checksum line, then JSON including log
hashes, result or error, and process wall time in seconds). An interrupted
replacement is not a successful run. Before a rerun the entire
previous directory moves to `history/<ID hash>/<Unix time in nanoseconds>`.
History includes failures and is neither pruned nor used for resume.
Checksums detect damage, not deliberate tampering.

Reuse checks the whole job including extra fields, shared `conditions`, working
folder, platform/host, common device visibility, thread and library path variables
(see `_identity`), executable and every declared input file by path and content.
Inherited `OPENASR_GGML_CPU_THREADS`, `OPENASR_GGML_BACKEND`,
`OPENASR_GGML_USE_SCHEDULER` and `OPENASR_GGML_CPU_ACCELERATOR` now affect
reuse when set, even to an empty string. With all four absent the fingerprint
format is unchanged. For older records, rerun affected jobs without `--resume`
if a past override cannot be ruled out; its absence today cannot prove the
old environment. For a sweep, pass each setting to an adapter in the job's
`argv` and record its effective value. Declare CPU affinity, quota and outer
concurrency explicitly; a thread count alone does not identify the CPU budget.

Keep candidate-specific revisions and dependencies off the shared conditions
and reference job. Declare **all** indirect dependencies in `inputs`, including
scripts, wrapped binaries, libraries, weights and actual data files, not just
manifests. Use job metadata or conditions for device identity, driver, runtime,
remaining environment and protocol changes. There is no automatic dependency
or hardware discovery. `model` scopes the fingerprint. `metrics` defaults to `["rtf"]`. Each measurement must end with e.g.
`{"metrics":{"rtf":0.12,"peak_rss_bytes":459813120}}`. Missing required metrics
or a required output digest invalidate reuse. Do not mutate inputs during runs. Inputs are checked before and after
successful execution. Each run or inspection starts with an empty digest cache.
Within that call, unchanged device, inode, size, mtime and ctime (nanoseconds)
allow digest reuse on POSIX. Windows and missing or whole-second change times
fall back to hashing. Checks are outside `elapsed_s` but may warm filesystem caches;
process cold start is not a cold disk measurement.

`runner.inspect_jobs(plan_path: Path, state: Path)` is read-only. It returns
plan-order dictionaries with `job`, `status`, `result`, `elapsed_s`. Only
`valid` is usable as evidence. `failed` retains elapsed time; `missing` (no record)
and `stale` (changed, incomplete or corrupt evidence) expose neither. Inspect
between runs for a consistent view. A valid JSON object does not establish
metric correctness or model qualification.

Run synthetic tests from this folder: `python3 -B -m unittest -v test_runner`.
