# Modelbench

Run `python3 tooling/modelbench/bench.py --help` from the repository root with Python 3.11 or later. Keep plans, private inputs and results outside the repository.

1. [Probe](PROBE.md) one clip and inspect actual device placement, fallback and output quality.
2. [Stage](STAGING.md) authorized builds and verify their digests.
3. [Run](RUNNER.md) interleaved comparisons in an isolated measurement window.

A quick probe is exploratory. Record build, pack and input identities, driver, measurement boundaries and logs for [qualification](../../docs/MODEL_ONBOARDING.md).

## Qwen session baseline on macOS

`python3 -B tooling/modelbench/qwen_baseline.py plan` prints the fixed matrix without
loading any pack. For a baseline build, compile the `qwen_baseline` Core example
on the old session; use an optimized build for timings. Rebuild the same probe
against a candidate for comparison. For example, with a fresh temporary
`OPENASR_HOME` and both Cargo build directories under the working tree:

```sh
/usr/bin/lockf -k /tmp/openasr-heavy.lock nice -n 15 cargo build --offline -j 4 \
  --release -p openasr-core --example qwen_baseline
python3 -B tooling/modelbench/qwen_baseline.py evidence --packs /path/to/local-packs.json \
  --binary target/release/examples/qwen_baseline --output target/qwen-baseline/evidence
```

The pack file maps `small-q8`, `large-q8`, `large-fp16`, `rumble-q8`, and `aligner`
to `{ "path": "absolute local .oasr path", "sha256": "trusted pack digest" }`.
Use only packs already obtained and verified. The driver checks digests, uses a
fresh home for each process, and never installs a pack. Omit `--filter` for the
full matrix. Truncation has a separate tiny-CPU budget regression. Use `measure
--exclusive` instead of `evidence` only in an approved idle machine window.
Each timing cell runs five independent processes, one first wave and three
warm waves per process. It reports medians and ranges across processes (warm
waves are first reduced within their process), and whole-process peak RSS, not
warm-only or GPU memory. Only the streaming API can report first visible text;
if no partial is emitted, that value is time to final text, not first token.

A submitted concurrency width is not a graph-width receipt. CPU may serve the
wave without native batching, and the legacy batch loop does not emit the same
per-request token trace as the serial driver. Check placement, graph lifecycle,
slot results and stderr; missing evidence is not equivalence. Keep generated
JSONL and stderr private and untracked.
