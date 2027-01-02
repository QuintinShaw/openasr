# Releasing

OpenASR uses a single workspace version. A version bump and annotated
`vX.Y.Z` tag pin the commit; they do **not** publish. Publishing is a
maintainer-triggered `workflow_dispatch` of `.github/workflows/release-core.yml`,
the same posture as the desktop product's `release-desktop.yml`.

Feature, fix, and other content changes go through pull requests as usual.
The release bump may be pushed directly to `main` as a single
`chore(release)` commit plus its annotated tag; ordinary CI still runs, but
the release workflows do not. Routine CI is PR-only to avoid rebuilding every
merge; its narrow `main` push gate runs only for this direct `chore(release)`
commit.

## Versioning

The version lives in exactly one place: `[workspace.package] version` in the
root `Cargo.toml`. Every member crate inherits it via `version.workspace =
true`, and the `openasr-core` / `openasr-server` / `openasr-system-audio`
entries under `[workspace.dependencies]` are plain path dependencies with no
version pin to keep in sync.

Two lockfiles pin the workspace crates and must be regenerated alongside the
bump, or CI's `--locked` builds fail:

- the root `Cargo.lock`
- `tooling/system-audio-check/Cargo.lock` (standalone CI-gate workspace,
  depends on `openasr-system-audio` by path)

## Catalog compatibility

Verify every source against its identity and strict signature envelope. Reject
malformed JSON, unsupported catalog majors and missing required fields. Verify,
parse, filter and validate before replacing a good cache. Production network
and cache entries must be public; keep staged previews out of the shared cache.
On failure, including invalid signed content, try the verified cache. Only the
default source may then fall back to the signed embedded snapshot. Network
and cache must meet `$OPENASR_HOME/catalog.epoch`.
Only verified embedded and explicit local/bundled boot catalogs may fall below
that floor: warn, report degradation and never lower the floor. Check
`catalog.degraded.json`, `openasr doctor` and `GET /health` (`catalog_degraded`).

Ignore additive business fields and preserve unknown language codes. Hide only
entries with unknown model kind, license class, capability role, backend vendor,
file role or activation state, or unsupported host ABI schemas. Do not print compatibility filtering details on stderr. Unknown
speaker/timestamp sources require external processing, not native support.
Filtering follows deserialization: mixed signed catalogs for v0.2.4–v0.2.10
must retain `ggml_revision` and `ggml_headers_sha256` on schema 4 entries.
Preserve [historical lookups](../tooling/release-manifest/README.md#historical-backend-lookups),
including IDs, payloads and availability requirements.

## Windows GPU plugins

Windows x64 ships a neutral BACKEND_DL host with CPU rescue, not static GPU
sidecars. Windows ARM64 remains CPU-only. Rebuild schema 3 modules for host ABI
`schema_version = 4`. Match the host fingerprint and `ggml_host_surface_sha256`;
revision and header digest are provenance only. For Git-free builds supply the
original 40-digit lowercase commit via `OPENASR_GGML_REVISION_OVERRIDE`.
Use a fresh `git -c core.autocrlf=false clone --recurse-submodules <url>` for
both builds. The surface hashes raw bytes, including shared `ggml-cpu-impl.h`,
GPU sources and build rules. Changing Git settings does not restore LF after
checkout. Never repin `SCREENED_SURFACE` to work around CRLF differences.

With MSVC v143, Ninja and Python 3.11+, set `CUDA_PATH` for CUDA 12.8.1 or
`HIP_PATH` for HIP SDK 26.Q1, put the SDK's `bin` on `PATH`, then run
`python tooling/release-manifest/windows_shared_plugin.py cuda --build C:\oa\cuda`
(or `hip` with a fresh short output path). Recheck target selection after ggml
updates. Shared binaries do not confer qualification across targets. Verify the
signed catalog, rehash every plugin and vendor file, and probe the exported API
on the exact provider, device and supported driver. Ordinary product use,
including Auto, requires activation; local import alone is not activation.
Isolated qualification and verified local trials have separate gates.

## Cutting a release

1. On `main`, run:

   ```bash
   scripts/bump-version.sh X.Y.Z --notes "Release highlights go here."
   ```

   `--notes` is **required** (the script fails closed without it, or with a
   blank/whitespace-only value): it becomes the message of an *annotated*
   `vX.Y.Z` git tag, which `release-core.yml` reads verbatim as the
   release's **Highlights** section. Write it like the top of a changelog
   entry -- one or a few lines of plain markdown, no need to restate the
   version number.

   The script bumps the version, regenerates both lockfiles, self-checks the
   result with `cargo metadata --locked`, commits `chore(release): vX.Y.Z`,
   and creates the annotated `vX.Y.Z` tag on that commit. It is idempotent:
   rerunning with the same version and no pending file changes skips the
   commit, and if the tag already exists locally it is left alone (delete it
   first with `git tag -d vX.Y.Z` to redo the notes).

2. Push the commit **and** the tag together (this is only the pin; it must
   not start a release):

   ```bash
   git push --follow-tags
   ```

   Pushing just the commit without the tag (plain `git push`) leaves nothing
   for `release-core.yml` to check out. The dispatch fails closed until the
   annotated tag exists on origin.

3. Confirm `main` is green at that bump commit, then dispatch `Release core`
   (`release-core.yml`) from **protected `main`**. The `version` input must
   equal `Cargo.toml` -- it confirms the committed pin and cannot override
   it. For a new draft the annotated tag must peel to this same commit.
   Agents do not dispatch this workflow.

   ```bash
   gh workflow run release-core.yml --ref main -f version=X.Y.Z -f stage=draft
   ```

   - `draft` is the default. It creates the draft and calls
     `release-binaries.yml` once with `formal_release: true`. It has no
     B2 step. Repeating it for an existing release fails closed.
   - `sync-cdn` checks the draft's complete subject set and stages public
     provider bytes after `core-release` approval. It does not publish the
     release or change the catalog.
   - `publish` checks the completed draft again, runs the family gate and
     waits for `core-release` approval before deploying the signed
     PublishedInert catalog and publishing. Neither follow-up can create a
     release, rebuild binaries or operate on an already published release.

### Release notes structure

Every release body has three sections:

- **Highlights** -- the `--notes` text from the annotated tag, verbatim.
- **What's Changed** -- GitHub's auto-generated PR list between this tag and
  the previous one, plus a "Full Changelog" compare link.
- **Install & Verify** -- one bullet per shipped platform archive (label +
  direct download link) plus a `sha256sum -c` snippet, generated from the
  release's actual asset list. Never hand-written, so it can't drift the way
  a fixed "macOS arm64 and Linux x86_64" sentence would once more platforms
  ship.

No pre-release channels: the core releases plain `X.Y.Z` versions only.

## Manual runs

`Release core` is `workflow_dispatch` only. Always use the same `version`.
Choose the stage explicitly at each boundary. Failed build or aggregation jobs are recovered only with
GitHub's **Re-run failed jobs** on the original release run, which preserves
its exact tag/source/artifact lineage.

`workflow_dispatch` on `Release binaries` (`.github/workflows/release-binaries.yml`)
is diagnostic-only: `only_target` is mandatory and the run may publish only
Actions artifacts for that one matrix row. It cannot aggregate or attest a
release subject set and cannot upload, replace, or delete either draft or
public GitHub Release assets. Full release assembly is available only through
the `formal_release` capability declared on `workflow_call` and supplied by
`Release core`.

For a Windows diagnostic, set `sign_windows: true` to exercise Certum and
approve the `windows-signing` environment. Leave it false for a credential-free
build: the final Actions artifact ends in `-unsigned`, with the same internal
file layout. Dispatch from the exact source branch/commit being tested and
leave `ref` empty to use it. Signed runs require a branch allowed by the
`windows-signing` environment (`main` or `ci/certum-signing`).

The core GitHub Release is created as a **draft**. This is load-bearing for the
Windows plugin topology: provider payload hashes exist only after the release
matrix has built them, while the neutral host resolves those hashes from the
production-signed catalog. Core 0.1.34 and later publish no legacy whole-engine
Windows sidecars and no per-release `backends-manifest.json`.

Artifact publication and runtime capability activation are separate. A signed
provider pack may be public as `PublishedInert`, but ordinary Auto and explicit
selection reject it. Real-hardware evidence can therefore test the exact public
bytes without exposing an unqualified provider to users.

### Publish backend assets and their signed catalog

Review and test the draft before staging the bytes. Catalog and qualification
signing stay on the maintainer's machine. Windows Authenticode signing runs
separately in GitHub Actions; publication still requires environment approval.

1. Dispatch `Release core` with `stage=draft`. It creates the draft and lets its single
   formal `release-binaries.yml` call build and checksum the complete release
   matrix. Approve the single `sign-windows` job on `windows-2025`. The job
   reads `CERTUM_USERNAME` and `CERTUM_OTP_URI` from its `windows-signing`
   environment even when called by `release-core.yml`; no secrets are passed
   from the caller or exposed to build legs. One SimplySign session signs and
   verifies the built Windows PEs with Certum (publisher: XIAO YUNTIAN).
   `tooling/windows-signing/sign.ps1 -Path <file>` also supports individual
   files in an existing SimplySign session. Vendor DLLs bypass signing.
   Missing signatures block release; packaging, checksums and attestation
   consume the signed bytes.
   The one-target diagnostic cannot assemble or mutate a release.
2. After testing the draft, dispatch `stage=sync-cdn` and approve the
   `sync-backend-cdn` job in the Actions UI. It runs under the
   `core-release` GitHub Environment (required reviewers) and executes
   `scripts/sync-windows-backend-cdn.sh vX.Y.Z --allow-ci`. The job verifies
   and copies each unique file declared by the 1 Vulkan, 6 CUDA, and 14 HIP
   release entries. The [shared Windows builds](#windows-gpu-plugins)
   produce one signed DLL per provider. Qualification stays target-specific.
   Both local and CI staging take the draft mutation lock. The job verifies
   the release workflow, hosted runner, tag commit and Sigstore subjects
   before checking the six objects against every referring entry. It
   checks all existing B2 keys before the first upload to
   `https://dl.openasr.org/core/vX.Y.Z/`. Uploads are idempotent
   and never overwrite a different object at the same key. GitHub is the
   provenance mirror, not a runtime download fallback.
3. On a clean checkout of the exact `vX.Y.Z` tag commit, supply the production
   catalog seed locally using your usual secure method. Run both steps together.
   The first verifies the source and signs the qualification manifests. The
   second runs only after the draft signatures have been read back and verified.

   ```bash
   tag=vX.Y.Z
   scripts/sign-and-verify-qualification-manifests.sh "$tag" &&
     scripts/prepare-windows-backend-catalog-release.sh "$tag"
   ```

   Each script isolates the seed from Cargo and network tools. The catalog
   signer uses the same executable for both the public and full catalogs.
   Starting with 0.2.2, GitHub carries a single
   `openasr-X.Y.Z-windows-qualification-index.json` and its detached
   `.signature.json` index. The signer uploads only the latter, downloads
   both, and verifies every original signed pair. From 0.2.3, the attested
   `catalog.backends.candidate.json` also carries the 21 backend descriptions.
   Use `gh_release.py download-packs` to materialize them locally. Keep the
   separate descriptions on 0.2.2 because its tagged workflow reads them
   directly. The finalizer refuses to publish
   without the full signature set. If an aborted run leaves
   `openasr-X.Y.Z-qualification-mutation.lock` on the draft and no uploader,
   sync, signer or finalizer is running, delete that asset before retrying.
4. Review the prepared catalog. If the first command succeeded but the
   second failed, rerun only the second after resolving the error. It verifies
   the release entries and their live CDN bytes, merges them, advances the
   epoch, and signs the full and public catalogs. Releases from 0.2.3 carry `local-trial` for
   explicit local self-testing. Older releases carry `published-inert`.
   Both states require independent evidence for official activation. Review,
   commit, and push the five catalog/epoch files.
5. Dispatch `Release core` with `stage=publish`. It re-verifies the complete
   attested subject set (the same completeness gate as the original matrix, so
   a later CI-only fix can still see the draft), then runs the reusable
   pre-publication family contract against the immutable draft CLI and the
   real-pack CPU family gate.
6. Approve `authorize-publication` in the `core-release` Environment for both
   catalog deployment and GitHub publication. The job rechecks the draft,
   tag commit and current main before calling the sole deployment
   entrypoint, `.github/workflows/deploy-catalog.yml`, with
   `activation_transition: initial-publication` from 0.2.3
   (`published-inert` for earlier releases). The deploy job checks the signed
   catalog, CDN payloads, and released-binary compatibility before writing it.
   It compares the candidate with both currently served signed catalog pairs
   to preserve historical backend lookup and revocation. Changing a released
   pack or adding a target on a shipped ABI requires a new ABI.
   `finalize-notes` then rewrites Install & Verify from the real asset list.
   The `publish-release` job runs `scripts/finalize-core-release.sh` with
   `OPENASR_DEPLOY_CATALOG_RUN_ID` set to this orchestrator run. The
   reusable deploy workflow shares that run id, so the finalizer looks up
   the initial catalog deployment job on this run, binds the
   exact tag, source commit, catalog SHA, signature SHA, release subjects,
   and live CDN bytes (retrying the no-credential catalog/CDN plane for up
   to 10 minutes), then removes the GitHub draft flag.

Any failure leaves the GitHub release as a draft.

### GitHub Environment `core-release`

Create this Environment on `QuintinShaw/openasr` before the first
Actions-driven publish. Required reviewers must be enabled so the B2 write
key and the undraft step are not available until a human approves the job
in the Actions UI.

Environment secrets (not repository secrets):

- `B2_S3_ENDPOINT`
- `B2_APPLICATION_KEY_ID`
- `B2_APPLICATION_KEY`

Key policy: a dedicated B2 application key restricted to the release bucket
and the `core/` prefix with `listFiles` / `readFiles` / `writeFiles` only
(no `deleteFiles`), separate from the desktop installer key.

After publishing with `GITHUB_TOKEN`, the orchestrator explicitly dispatches two
independent GitHub Actions workflows. A token-created release does not trigger
new `release: published` workflow runs; those listeners remain available for
maintainer-created releases. Dispatch jobs run only after `publish-release`
succeeds, and a failed dispatch can be retried without repeating its sibling:

- `publish-core-channels.yml` moves Docker/Homebrew only after the canonical
  catalog/CDN plane is complete.
- `sync-release-to-cnb.yml` mirrors the published GitHub assets to
  [cnb.cool/openasr/openasr](https://cnb.cool/openasr/openasr). GitHub stays
  the signed source; CI downloads each public asset and uploads it. Local
  `finalize-core-release.sh` must not pull the matrix onto a maintainer
  laptop for this. Missing `CNB_TOKEN` skips; a token present with a failed
  upload fails that workflow only and does not roll back GitHub.

### Qualify and activate one exact backend after publication

1. Dispatch `.github/workflows/qualify-windows-backend.yml` on the exact release
   tag (`--ref vX.Y.Z`) for one `(provider, device_target, backend_id, model_id,
   quant)` cell. The workflow accepts only an already-public stable release and
   re-hashes every executed release subject against `SHA256SUMS` and build
   provenance.
2. The qualification workflow emits separately attested placement/resource
   evidence (`backend-hardware-evidence-*.json` plus its raw audit) and
   token/transcript evidence (the projected matrix, receipts, and traces). It
   proves the exact provider, target, backend id, artifact tree, pack, fixture,
   driver, FullDevice placement, cold/reuse behavior, and fresh-process nonces.
   It never edits a release or catalog and never grants runtime authority.
3. Once the run ids cover every required matrix cell for that exact backend,
   run `scripts/activate-windows-backend-catalog-release.sh vX.Y.Z BACKEND_ID
   RUN_ID...` locally with the production signing seed. The script independently
   authenticates and replays `PublishedInert -> Qualified -> Activated`, verifies
   the intermediate Qualified projection, and signs one new reviewed catalog
   epoch. A separate public Qualified epoch is not required.
4. Review, commit, and push the catalog/epoch files, then dispatch
   `.github/workflows/activate-backend-catalog.yml` with those run ids and the
   exact authorization text `activate:<backend_id>`. The reusable deploy workflow
   replays both gates before deployment; qualification success alone cannot
   activate anything.
5. To fail safe, prepare a one-way exact-backend revocation with
   `scripts/revoke-windows-backend-catalog-release.sh`, then dispatch
   `.github/workflows/revoke-backend-catalog.yml` with
   `revoke:<backend_id>`. Revocation preserves old bindings for audit and cannot
   activate another backend as a side effect.

Hardware qualification is exact-target and exact-backend scoped: an `sm_89`
receipt cannot approve `sm_75`, a HIP/Vulkan/CPU result cannot approve CUDA, and
placement evidence cannot replace token correctness. A failed post-publication
qualification leaves the release public but the provider inert and unselectable.
See `tooling/release-manifest/README.md` for the two gate authorities and local
validation commands.

## Reusing a signed Windows backend set

Core and Windows accelerator releases have separate identities. For a new
Windows pack set, omit the target from `tooling/release-manifest/backend_reuse.json`.
For reuse, pin the target to a previous stable release that owns the original
assets and its peeled commit. Never point to another reference. Review this
decision before tagging. A pending review blocks a changed recipe before draft
creation. A failed check must not silently start a replacement build.

The normal Windows compile job compares the pre-release neutral host ABI with
the signed source pack set. This does not test a physical GPU. For unchanged
plugin inputs the original recipe comparison is sufficient to select reuse.
For changed inputs, review the diff and collect compatibility evidence before
authorizing a reference. For a later delivery-only edit to the same version,
pin the original `review_commit` and preserve the device receipts. The
verifier checks ancestry, the exact file list and the original digest.
See [the release tooling guide](../tooling/release-manifest/README.md).
Do not use this path to deliver changed accelerator code or a security fix in
a plugin. A conflicting same-ABI replacement requires a separate migration.

For a CLI or Skill update, compare two annotated tags before spending GPU
build time. Both tags must be available locally and in the canonical
repository. Use Python 3.11 or newer, authenticated GitHub CLI, a clean
checkout with the current production-signed public catalog, and the exact
target neutral host archive. Run from the Core root.

```sh
scripts/prepare-windows-backend-catalog-release.sh --backend-reference v0.2.4 \
  --reuse-from v0.2.3 --staged-host /path/openasr-0.2.4-windows-x86_64-neutral.zip \
  --reference /path/backend-reference.json
scripts/verify-release-completeness.sh --backend-reference v0.2.4 \
  --reuse-from v0.2.3 --reference /path/backend-reference.json
```

Only builds with the v2 rescue contract qualify. A previous v1 candidate
with the same version fails the contract check. Before restaging, verify
that the CDN serves the new digests for every reused URL. Catalog epoch
2026081515 is reserved for a retired signed candidate.

Preparation writes a new local plan. Add `--dry-run` to check without
writing. Both modes read GitHub and the CDN. Neither uses a signing seed.
The plan preserves the source names, versions and SHA-256 digests. Never
rename an old DLL, copy entries into a new ABI slot or relax a revocation.
The source host, candidate, pack records and payloads must be covered by
the original build statement. Both public replicas must match the signed
snapshot. The input comparison covers the tracked build recipe, including
toolchain pins and the ggml revision. It ignores CLI sources, Skill files,
signed catalog snapshots and local package version bumps. It does not
measure the actual compiler installation on a runner.

A staged neutral host supplies an early ABI check only. Verification fetches
the target host and its own release attestation independently, rechecks the
live catalog and compares the complete reference including both host hashes.
An unverified plan grants no permission to install, load or publish. The
reference check covers GPU assets only. Keep the full release, qualification,
signing and deployment gates. The hosted workflow selects the full matrix by default. Reuse removes only
the three Windows plugin builds and publishes `windows-backend-reference.json`
under the new host build attestation. Keep the original URLs, filenames, pack
versions, qualification manifests and signatures. Do not sign new manifests,
sync GPU bytes or bump the catalog epoch for a reference. The catalog job still
checks the current signed pair and records the release binding without pushing
a new deployment. A missing target attestation blocks final verification.

Before publication, stop on failure and retain the last stable release. Fix the
review or build in a new candidate according to the release policy. After
publication, preserve both tags and handle revocations through the signed
catalog process. Do not replace assets in either stable release.

## Legacy backends manifests

`backends-manifest.json`, its signature, and the whole-engine Windows GPU
sidecars are historical compatibility tooling for core 0.1.33 and earlier.
Do not generate, sign, attach, or CDN-sync them for core 0.1.34 or later.
Current releases distribute one neutral Windows host plus target-scoped
CUDA, HIP and Vulkan backend packs. The production-signed model/backend catalog is their
only activation trust plane.

## Homebrew tap

`publish-core-channels.yml` bumps
`Formula/openasr.rb` in [`QuintinShaw/homebrew-tap`](https://github.com/QuintinShaw/homebrew-tap)
(version + per-target sha256 for `macos-arm64`, `linux-x86_64`, `linux-arm64`,
read from the just-published release's `SHA256SUMS`) and pushes straight to
that repo's `main`. It uses `scripts/update-homebrew-formula.py`, which fails
closed if the formula's shape does not match what it expects (e.g. a target's
`url` line has no corresponding `--sha256` given), rather than risk writing a
formula with a stale hash paired with the new version.

This needs a `HOMEBREW_TAP_TOKEN` repository secret: a **fine-grained GitHub
PAT** scoped to the `QuintinShaw/homebrew-tap` repository only, with
**Contents: Read and write** permission (nothing else). If the secret is not
set, the job prints a `::notice::` and skips -- the release itself still
succeeds and stays green; the tap formula just does not get bumped for that
release (bump it manually by re-running the `update-homebrew-tap` job, or by
hand, once the secret exists).

## Docker Hub images

`publish-core-channels.yml` runs only after the GitHub draft is published by
the catalog/CDN finalizer. It builds runtime images from the published Linux
release assets (no second cargo build inside Docker):

- CPU multi-arch (`linux/amd64` + `linux/arm64`) from
  `openasr-<version>-linux-x86_64.tar.gz` / `linux-arm64.tar.gz` via
  `docker/Dockerfile.release`
- CUDA (`linux/amd64` only) from `openasr-<version>-linux-x86_64-cuda.tar.gz`
  via `docker/Dockerfile.cuda.release`

Images push to Docker Hub under the `quintinshaw` namespace:

```text
quintinshaw/openasr:<version>
quintinshaw/openasr:latest
quintinshaw/openasr:sha-<short>
quintinshaw/openasr:cuda-<version>
quintinshaw/openasr:cuda-latest
quintinshaw/openasr:cuda-sha-<short>
```

`latest` / `cuda-latest` move only on a successful formal release
(`mark_latest: true`). Images ship the CLI binary plus bundled
`model-registry` metadata only -- never model weights. Data lives under
`OPENASR_HOME=/data`.

This needs a `DOCKER_PAT` repository secret: a Docker Hub access token for
user `quintinshaw` with permission to push `quintinshaw/openasr`. If the
secret is not set, the job prints a `::notice::` and builds without pushing
-- the GitHub Release itself still succeeds; only the Hub publish is skipped.
A red Docker job fails that leg of the workflow only and does not delete or
roll back the already-published Release.

The distribution gate and Homebrew formula updater check out helper scripts
from the repository default branch, not the release tag, so a later CI-only
fix still applies when repairing an already-public tag. Docker images still
build from the tag's Dockerfiles and the published Linux tarballs.

Manual dry-run / re-publish against an existing tag:

```bash
gh workflow run publish-core-channels.yml -f tag=vX.Y.Z
gh workflow run docker-release.yml \
  -f version=X.Y.Z -f tag=vX.Y.Z -f push=false -f mark_latest=false -f variants=all
```

Local source-build Dockerfiles (`docker/Dockerfile`, `docker/Dockerfile.cuda`) remain for
development and `docker-smoke.yml`; they are not the release path.

## China mirror (CNB)

`sync-release-to-cnb.yml` runs on `release: published` for a stable `vX.Y.Z`
core tag (not `desktop-v*`). It does not require the tag to be GitHub
`latest`, so a later repair of an older tag is still valid. The job streams
one GitHub asset at a time through `scripts/sync-release-to-cnb.sh` and is
idempotent: already-mirrored names with a matching size are skipped.

Repair or finish a partial mirror:

```bash
gh workflow run sync-release-to-cnb.yml -f tag=vX.Y.Z
```

`sync-main-to-cnb.yml` only fast-forwards git `main`. It never copies release
assets.

### Mainland GPU availability before activation

The default draft and B2 staging paths do not create CNB releases. After
explicit approval to create a **public CNB tag and release** with the verified
GPU files, use `sync-cdn` with `publish_cnb_assets` checked. This requires
`CNB_TOKEN` in `core-release`. Do not select it for a private draft.
The GitHub release stays a draft. The later channel sync adds the other files.

Before catalog deployment the publish job requires every current GPU object
to return a 302 from `dl.openasr.cn` to the matching CNB release, support
a byte-range read and match the signed size and SHA-256. A missing mirror
blocks publication even when B2 works. Verify independently from the repo root
with `python3 tooling/release-manifest/verify_china.py model-registry/catalog.public.json X.Y.Z`.
Never overwrite mismatching published bytes to pass the gate.
