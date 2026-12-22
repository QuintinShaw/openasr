# Model qualification

The reports here preserve historical results. No new Markdown audit is required.
The loader inventory is still a source-test input. The old migration ledger
grants no release exemption.

For focused A/B probes, incremental runs and stage diagnostics, see
[Modelbench](../../tooling/modelbench/README.md). Its summaries do not grant
qualification or replace actual backend checks.

For a complete integration, run from Core with the pack sidecars, measurements
and pinned repository revision available:

```sh
python3 tooling/publish-model/scripts/qualification.py --model MODEL_ID
```

Keep raw logs outside the repository. Export one sanitized JSON result per
registry ID to `tooling/publish-model/qualification/<id>.json`. The executable
[fixture](../../tooling/publish-model/scripts/qualification_test.py) shows the
shape. Never copy synthetic measurements into production evidence.

- Bind `id`, `family`, `kind`, `hf_revision` to the candidate. Use the family
  or model ID as `case` and hash the actual regression output reference at
  `tooling/family-regression/goldens/<case>/golden.txt` into `golden_sha256`.
  Include a domain-specific golden for auxiliary packs even if the download
  smoke test only verifies the file.
- Key `quants` by exact quant ID. Each result records the pack `sha256`,
  `runs` by OS/backend (see `REQUIRED` in the checker), a `comparison_lane`,
  a named `peer` and pre-agreed upper bounds under `comparison.<metric>.limit`.
  At minimum compare quality error, RTF and peak bytes. Include any additional
  latency or quality requirements in the same units as the measured lane.
- Record a sanitized device description, actual backend, real-weight and
  golden-match flags, fallback flag, positive RTF and peak bytes, GPU utilization
  percentage on GPU runs and a distinct log digest per measurement. Report
  comparisons on the same inputs and hardware. Keep the underlying logs for
  review. The checker validates consistency, not the provenance of a benchmark.

The public manifest gate checks the candidate before network validation.
Catalog CI and signing check new or changed artifacts and revalidate present
results. Existing unchanged entries are not retroactively certified. A passing
result does not authorize uploads, signing or distribution.
