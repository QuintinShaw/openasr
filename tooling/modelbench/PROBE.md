# Core probe

`core_probe.py` is a Python 3.11+ standard-library adapter for a local OpenASR
CLI binary's internal `bench-entry` interface. Import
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

## Optional stage diagnostics

Use `quick --profile` (or `core_probe.py --profile`) in a separate job, never
for qualification. The probe clears inherited diagnostics, including legacy
flags used by older binaries, and sets `OPENASR_DIAGNOSTICS=timing` only on
request. The current Qwen encoder timing reports setup and compute in
microseconds converted to milliseconds. Families not yet migrated do not
produce their legacy detailed timings through this switch.

The probe strips inherited seq2seq and Whisper traces even with `--profile`:
these can expose tokens or tensor values. It does not enable the independent
`tokens` or `tensors` diagnostic categories. Outside the probe, opt in to a
seq2seq JSONL trace with `OPENASR_DIAGNOSTICS=tokens` and
`OPENASR_SEQ2SEQ_TRACE_FILE=/path/to/new.jsonl`. The header reports observed
backend provider and device, and `mode` is `unknown` (cold/reuse is not inferred).
The file may contain transcription content; protect it accordingly. The trace
is diagnostic, not release correctness evidence. For existing sanitized logs, offline
`bench.py profile` accepts only Whisper `encoder_graph` and `decoder_graph`
`event=detail status=ok` timings. `total_ms` includes `graph_build_ms`,
`upload_ms` and `compute_ms`. Samples count graph observations, not tokens.

`stages` uses the same allowlist as offline `bench.py profile`. It reports
`samples`, `median_ms` and `sum_ms` per counter across the whole log, not per
request. Nested stages overlap; do not add their totals. Missing or unrecognized
counters are omitted, not zero. The probe does not forward raw child stderr,
even on failure.
