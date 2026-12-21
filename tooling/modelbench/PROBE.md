# Core probe

`core_probe.py` is a Python 3.11+ standard-library adapter for a local OpenASR
CLI binary's internal `bench-suite --run-single-entry` interface. Import
`make_job(job_id, binary, family, quant, pack, audio, backend, runs=3,
reference=None)` to construct a runner job. Paths in `argv` and `inputs` are
absolute; `reference` is an optional UTF-8 text file. All arguments are strings
except integer `runs`.

The command accepts the corresponding `--binary`, `--family`, `--quant`,
`--pack`, `--audio`, `--backend`, `--runs`, and optional `--reference` flags.
It creates a required single entry and a temporary isolated `OPENASR_HOME`,
runs the supplied binary without installing or downloading anything, and emits
one final JSON line. Failure, skipped entries, incompatible IPC, or missing
transcript fail nonzero. The transcript itself is not emitted; `output_sha256`
is the SHA-256 of its UTF-8 bytes. Null metrics are omitted.

Metrics are the suite's own best-of-N elapsed and RTF, process peak RSS, WER
and counts, transcript character and segment counts, and, for multiple runs,
`load_ms` (saturating cold-minus-best-warm) and `compute_ms` (best warm).
They are not medians. `requested_backend` is only a request via
`OPENASR_GGML_BACKEND`, not proof of the actual backend. Family and quant are
suite labels, not independent pack verification. This diagnostic is not a
qualification, baseline gate, or a substitute for controlled performance tests.
The adapter depends on the internal schema-version-1 envelope and transcript
capture support of the chosen CLI; other versions may fail.
