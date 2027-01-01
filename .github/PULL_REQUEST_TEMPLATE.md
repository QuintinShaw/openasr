## Summary

<!-- Briefly describe what changed. -->

## Why

<!-- Explain the problem, issue, or launch need. -->

## Changes

<!-- List the important code, docs, tests, or template changes. -->

## Tests run

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo nextest run --workspace` (included in `family conformance`)
- [ ] `cargo test --workspace --doc`
- [ ] `cargo deny check`

## Manual smoke checks

<!-- Add CLI/API/example smoke checks, if any. -->

## Model-family changes (when applicable)

- [ ] I followed the root `AGENTS.md` model-family onboarding entry point and
      ran `cargo xtask family conformance --profile-id <profile-id>`.
      The ID is validated; checks run globally.
- [ ] I stated `core-only`, `staged release candidate`, or `public-ready`; I listed
      remaining requirements for the agreed target. Full onboarding includes
      [measured qualification](../docs/MODEL_ONBOARDING.md#step-4--gate-the-pack-runtime-and-output).
- [ ] Real-weight quality/performance claims have artifact-backed evidence;
      otherwise they are explicitly listed as unverified.

## Docs updated

- [ ] README or docs updated, if behavior or limitations changed.
- [ ] No docs overclaim current capabilities.

## Scope / non-goals

<!-- Call out what this PR intentionally does not implement. -->

## Artifact confirmation

- [ ] I did not commit model weights, large binaries, generated artifacts, secrets, or private audio.
- [ ] I did not add vendored runtime sources outside `crates/openasr-core/third_party/openasr-ggml`.
- [ ] I did not add unverified model download URLs or fake SHA256 hashes.

## Requirements

<!-- IMPORTANT: please do NOT delete this section. -->

- [ ] I have read and agree with the [contributing guidelines](CONTRIBUTING.md).
- [ ] I have reviewed this change, can explain it and take responsibility for maintaining it.
