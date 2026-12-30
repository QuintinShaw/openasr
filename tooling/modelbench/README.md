# Modelbench

Run `python3 tooling/modelbench/bench.py --help` from the repository root with Python 3.11 or later. Keep plans, private inputs and results outside the repository.

1. [Probe](PROBE.md) one clip and inspect actual device placement, fallback and output quality.
2. [Stage](STAGING.md) authorized builds and verify their digests.
3. [Run](RUNNER.md) interleaved comparisons in an isolated measurement window.

A quick probe is exploratory. Record build, pack and input identities, driver, measurement boundaries and logs for [qualification](../../docs/MODEL_ONBOARDING.md).
