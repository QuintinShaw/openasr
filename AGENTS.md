# OpenASR

OpenASR is a local-first Apache-2.0 speech-to-text core. Use
[architecture](ARCHITECTURE.md) for ownership and [contributing](CONTRIBUTING.md)
for setup, branch naming, checks and licensing. Read the affected code before
editing. Reuse existing patterns. Confirm new subsystems, patterns, public
contract changes and material scope or risk decisions. Size alone does not
require another approval. Explain non-obvious invariants in comments.

## Product boundaries

- Keep audio routing, trust decisions, signature checks, TLS, pairing,
  local-path validation and sandbox parsing in the open core. Fail closed
  with typed errors. Reject path traversal and use checked size arithmetic.
  Untrusted input must not cause panics. No telemetry,
  silent downloads, fabricated output or implicit remote fallback.
- Native is the default. Use explicit mock for local, offline, weight-free
  plumbing tests. For user audio, keep discovery and execution offline until
  authorized. Capability flags can trigger installs. Obtain consent for each model or
  capability download and separate acceptance of restricted licenses. Keep consent-pull in CLI
  handlers. Shared resolution and server transcription never pull. Only an
  authenticated operator may install through the server pull endpoint.
- Accept only `.oasr` at public pack boundaries. Keep cross-language mappings
  consistent with the [quant fixture](crates/openasr-core/tests/fixtures/quant_tag_cases.json).
  Never commit secrets, signing seeds, private material, weights, binaries,
  caches, unverified URLs or hashes, or customer audio. Only the catalog
  public verification key belongs in the tree.

## Model changes

- Adding or migrating a family: start with [onboarding](docs/MODEL_ONBOARDING.md).
  Use `cargo xtask family new` and `cargo xtask family conformance` with the
  intended profile. Keep the agreed target across intermediate PRs. See [lifecycle](docs/design/model-family-lifecycle.md)
  for ownership and [integration](docs/design/model-onboarding-contract.md)
  for dispatch and validation. Extend the single typed architecture row,
  with all facets explicit. Use generated projections, no parallel tables,
  wildcard or deferred escape. Keep shared layers family-neutral.
- For [pack changes](docs/format/OASR_PACKAGE_CONTRACT_V1.md), use PackEnvelope
  and PackVerifier. Pass VerifiedPack or AdmittedPack, never a bare path as
  proof. Verify each ingress once, including direct paths.
- Reuse shared compute, placement, cancellation and decode drivers. Consume
  typed capabilities rather than parsing provider names in family policy.
  Dedicated graphs need a structural reason and conformance coverage.
  For greedy autoregressive decoding, declare the exact policy, implement
  Seq2SeqGreedyDecodeStepExecutor and route through the shared strategy and
  run_seq2seq_greedy_decode_loop_v0. A private argmax loop bypasses the
  long-audio repetition guard (issue #60).
- For full onboarding, pass [qualification](docs/model-audits/README.md)
  and [catalog handoff](docs/MODEL_ONBOARDING.md#step-5--choose-the-integration-scope-and-close-the-release-handoff).
  Edit source metadata, not generated catalog entries. Weight-free checks
  do not qualify a release.

## Validation and collaboration

Use [CI](.github/workflows/ci.yml) for exact checks. Initialize ggml submodules
when a build needs them. Run targeted checks locally and full applicable gates
for delivery. Raise coverage for trust, catalog, dispatch, packs, auth, pairing,
system audio and downloads. Use `cargo nextest run --workspace` for process
isolation. Plain workspace cargo test can leak shared state and is not an
equivalent gate. Run doctests separately. Report only measured results.

Keep changes focused with tests and matching docs. Update the owning SSOT doc
when CLI, API, model, or release behavior changes; do not commit one-off
analysis notes, debug diaries, or completed task plans. Follow scoped Conventional
Commits with the PR or issue number and ASCII punctuation in code and titles.
No DCO sign-off is required. The human submitter must understand and maintain
the change, write PR descriptions, issues and review replies personally, and
disclose meaningful AI use only in the required PR field. No session URLs or
AI attribution trailers. Prefer contributor-written commit messages. Obtain
explicit approval for each commit, push, PR or external comment.
