# Contributing to OpenASR

OpenASR is the public, **Apache-2.0** open core of a local-first speech-to-text
platform, under active native ggml-backed ASR development. Contributions are
welcome — issues, docs, and focused PRs alike.

Before writing code, skim [AGENTS.md](AGENTS.md): it lists the load-bearing
invariants (fail-closed `native` default, explicit `--backend mock` test stub,
`.oasr`-only pack format, no silent downloads, open-core trust boundary) that a
PR must not regress.

Keep contributions aligned with active behavior and the [roadmap](docs/ROADMAP.md):

- the default executable backend is `native` (local ggml, fail-closed); `mock` is a deterministic opt-in stub (`--backend mock`) used in tests;
- `native` runs local `.oasr` packs and is fail-closed by staged boundaries;
- the only user-facing pack format is `.oasr` (GGUF-backed internally);
- no silent downloads: missing packs are installed only via explicit `openasr pull`, an interactive consent prompt (never under `--offline` or non-interactive runs), or the operator-only server pull API.

## Building from source

The native backend (ggml) is a **git submodule compiled from source**, so a plain
`git clone` will not build until you fetch it:

```bash
git clone --recurse-submodules https://github.com/QuintinShaw/openasr.git
# or, in an existing clone:
git submodule update --init --recursive
```

`crates/openasr-core/build.rs` invokes **CMake** to compile ggml (C/C++, plus Metal
on macOS), so you also need:

- a C/C++ toolchain (clang/gcc; Xcode Command Line Tools on macOS),
- `cmake`,
- on Linux, `libasound2-dev` (ALSA headers, required by `cpal`).

Rust is pinned by `rust-toolchain.toml` (edition 2024). The toolchain installs
automatically with rustup.

## Local setup

From the repository root:

```bash
cargo run -p openasr-cli -- --help
cargo run -p openasr-cli -- list
cargo run -p openasr-cli -- transcribe fixtures/jfk.wav --model whisper-small --backend mock --format json
```

## Testing

Default tests stay deterministic, local, and network-free.

```bash
cargo nextest run --workspace   # or: cargo test
```

Do not require model weights, runtime binaries, private data, or network access in
default test paths. Tests default to the CPU ggml backend.

On pull requests, [platform selection](.github/ci/platforms.sh) skips a native
job only if every changed path is known to be independent of it. CoreAudio
is checked separately from the iOS engine and Windows CLI. Changes to CI
selection, workspace manifests or unknown paths retain all three jobs.
Run `python3 .github/ci/test_platforms.py` when changing these rules.

## Useful local smoke checks

```bash
cargo run -p openasr-cli -- --help
cargo run -p openasr-cli -- list
cargo run -p openasr-cli -- verify /path/to/model.oasr
cargo run -p openasr-cli -- transcribe fixtures/jfk.wav --model whisper-small --backend mock --format text
cargo run -p openasr-cli -- transcribe fixtures/jfk.wav --benchmark --backend mock --model whisper-small --format text
cargo run -p openasr-cli -- doctor
```

## Optional Docker smoke

Source-build image (what `docker-smoke.yml` exercises; good for local tree changes):

```bash
docker build -t openasr:local .
docker run --rm -d --name openasr-docker-smoke -p 18080:8080 openasr:local
curl -kfsS https://127.0.0.1:18080/health
docker logs openasr-docker-smoke
docker rm -f openasr-docker-smoke
```

Published release images live on Docker Hub (`quintinshaw/openasr`,
`quintinshaw/openasr:cuda-*`) and are assembled from GitHub Release assets by
`.github/workflows/docker-release.yml` via `Dockerfile.release` /
`Dockerfile.cuda.release`. See [RELEASING.md](RELEASING.md#docker-hub-images).
Runtime images contain the binary and model-registry metadata only; they do
not include `perf/` bench-suite fixtures or baselines.

## Formatting and linting

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo nextest run --workspace
```

## Docs expectations

Update docs whenever behavior changes.

User-facing docs must stay explicit about:

- `native` default local-pack execution and fail-closed boundaries (`mock` is opt-in only);
- `.oasr`-only user-facing pack format;
- explicit consent before any model or capability download (no silent downloads);
- local-first, no-cloud-by-default posture.

## Safety and artifact policy

Do not add or commit:

- model weights;
- runtime binaries;
- downloaded caches/temporary download files;
- fake/unverified URL/hash metadata;
- secrets or signing seeds, or private audio.

## Apple CI routing

External PRs use GitHub-hosted Macs. For owner-authored same-repository PRs
and owner-triggered manual CI, a live `OPENASR_APPLE_LEASE` (Unix expiry in
seconds, at most five minutes ahead) can route the two Apple checks to
isolated single-job Macs with prewarmed dependencies. The checks are the
same on both paths. Keep fork workflow approval enabled for all external
contributors; review workflow changes before approving a run. Runner labels
do not enforce access control.

An absent or expired lease selects hosted Macs when CI evaluates the platform
selector. Already queued jobs cannot migrate. If the dispatcher is unavailable,
let the lease expire and rerun **all** CI jobs to reevaluate the selector.

## Branch naming

Use short descriptive branch names:

```text
feat/...
fix/...
docs/...
chore/...
test/...
```

## Commit and PR conventions

Commit and PR titles follow **Conventional Commits with a scope**, matching the
repository history:

```text
<type>(<scope>): <summary> (#<pr-or-issue>)
```

- `<type>`: one of `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `ci`, `chore`.
- `<scope>`: the affected module — e.g. `core`, `qwen`, `server`, `pull`, `catalog`,
  `ggml`, `oadp`, `windows`. Omit only for truly cross-cutting changes.
- Reference the PR or issue number, e.g. `fix(qwen): default native-GQA off on the
  discrete-GPU lane (#220)`.
- Use **ASCII punctuation** in titles (`-` not `—`, `->` not `→`, `...` not `…`).
- Keep one feature or fix per PR; open a follow-up rather than bundling unrelated work.

## AI usage

OpenASR is built with heavy AI assistance, and that is welcome — but the bar is
**human ownership, not human keystrokes**: whoever submits a change must understand
it fully, be able to explain any line without AI help, and own its maintenance.
**Disclose** meaningful AI involvement in the PR (the template has a field), and
write PR descriptions, issue reports, and reviewer responses yourself — not with AI.
The full policy and the rules for AI coding agents live in [AGENTS.md](AGENTS.md).

## Contribution license

OpenASR uses **inbound = outbound**: contributions are accepted under the same
[Apache-2.0](LICENSE) license that covers the project. No DCO sign-off is required.

## PR checklist

Before opening a PR:

- scope is focused;
- behavior changes include tests;
- docs are updated;
- `cargo fmt --check` passes;
- `cargo clippy --all-targets -- -D warnings` passes;
- relevant tests pass;
- no forbidden artifacts were committed;
- meaningful AI use is disclosed (see [AGENTS.md](AGENTS.md)).
