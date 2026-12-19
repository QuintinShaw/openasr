# Windows provider release and qualification authority

## Exact-cell backend qualification

`qualification_manifest.py` compiles one inert manifest for every exact Windows
CUDA/HIP target plus one generic Vulkan provider artifact. The Vulkan manifest
does not claim a physical target at release time; the isolated runner derives
and binds the exact `vk_caps_*` identity from the real device. The compiler does
not infer a provider or target from an asset filename. Instead it joins and
cross-checks:

- the final Authenticode-signed neutral ZIP, including the exact `openasr.exe`,
  complete unpacked tree, and host ABI;
- one `backend-pack-*.json` candidate and the exact plugin/vendor bytes it
  declares, including the signed Vulkan plugin and loader archive;
- the successful `actions/attest-build-provenance` output bundle and its subject
  digests.

ZIPs are streamed rather than extracted. The compiler rejects traversal,
Windows-unsafe names, case collisions, encrypted/non-regular entries, byte/tree
drift, host/plugin ABI drift, and an attestation missing any referenced release
subject. It computes both the ordinary backend archive tree with its `vendor/`
install prefix and the qualification namespace's empty-root tree; those are
different identities and must not be substituted for one another.

`.github/workflows/release-binaries.yml` copies the `bundle-path` from the
successful attestation attempt to the stable release asset
`openasr-<version>-build-provenance.bundle.json`, then emits collision-free
`openasr-<version>-qualification-<exact-cell>.json` files. These files and the
bundle are publication metadata only. They follow the attested build, contain
no activation mode, and never enter the ordinary backend catalog.

From Core 0.2.2, the release carries two Windows qualification indexes. Each
cell keeps its original canonical bytes, signed URL and detached signature.
To recover all pairs into an empty directory for inspection, run

```bash
python3 tooling/release-manifest/gh_release.py download-qualifications \
  vX.Y.Z "$empty_directory" --repo QuintinShaw/openasr --signed
```

The 0.2.2 tag produced individual pairs before this transport change. Keep
its original backend packs and checksums for the tagged Windows workflow.
To recover a draft index from verified backups, use `release_metadata.py`
with `manifests` then `signatures`, passing the backup directory and bare
version to each. Use tooling on protected main with the same release matrix.
Hold the draft mutation lock during replacement and verify every restored
pair with the tagged verifier before and after upload. Repacking requires no
private key. If signing again is necessary, restore the individual layout
under the lock first, then run the original signer at the exact tag. Existing
public releases retain their original layout.

From 0.2.3, the build still attests every exact backend description. The
downloadable `catalog.backends.candidate.json` contains all of them, so the
release omits the separate `backend-pack-*.json` files. `SHA256SUMS` lists
physical build downloads only. The finalizer verifies the signed statement
against the tagged build and checks every physical and reconstructed digest.
To inspect the resulting entries, use an empty local directory.

```bash
python3 tooling/release-manifest/gh_release.py download-packs \
  vX.Y.Z "$empty_directory" --repo QuintinShaw/openasr
```

This command unpacks metadata only. It grants no device activation.

The workflow never receives the production Ed25519 seed. While the GitHub
release is still a draft, a maintainer checks out its exact tag and runs the one
local atomic command:

```bash
OPENASR_CATALOG_SIGNING_KEY_SEED_HEX=<real production seed> \
  scripts/sign-and-verify-qualification-manifests.sh v<version>
```

The script requires a clean checkout at the exact tag, verifies every release
byte against its manifest and the offline Sigstore bundle, confirms the local
annotated tag object and peeled commit still equal GitHub's current tag, asks `gh attestation
verify` to enforce repository/workflow/source/predicate/non-self-hosted-runner
constraints, signs every exact cell required by the tagged release matrix
(currently 21) in the qualification-specific domain,
uploads only detached signatures, and re-downloads every pair for production-root
verification. A failure at any point leaves qualification incomplete; it never
publishes a catalog entry or activates a provider.

The signer, the CDN sync, the formal Actions upload path, and the `draft -> published`
transition acquire the same atomic draft-release asset lock before reading,
replacing, or publishing manifests/signatures. Lock ownership is nonce-bound,
and release completeness rejects a stale lock, so a local signing run cannot
race release-asset replacement or cross publication.
The finalizer rebuilds the exact manifest/signature set from the release's
backend packs and re-verifies artifact hashes, the qualification signature, and
Sigstore provenance while holding that lock. Manual workflow dispatch remains
diagnostic-only and cannot recover, replace, sign, or publish release assets.

Run generator and workflow contract tests with the shared release-manifest gate:

```bash
python3 -m unittest discover -s tooling/release-manifest -p '*_test.py'
```

This directory owns the open-core release metadata and the two evidence gates
for the terminal Windows topology: one CPU-neutral `GGML_BACKEND_DL` host plus
optional signed Vulkan, CUDA, and HIP provider packs. It does not own Desktop
UX and it does not provide an alternate whole-engine sidecar switch.

## One catalog, two evidence gates

`backend_catalog.py` constructs, merges, and verifies provider entries and CDN
payloads. `backend_target_identity.py` is the shared target vocabulary:

- CUDA: one exact `sm_XX` or `sm_XXX` target;
- HIP: one exact `gfxXXXX` target (including a permitted trailing letter); and
- Vulkan: one `vk_caps_<vendor-id>_<device-id>_<pipeline-cache-uuid>` capability
  class, with 8, 8, and 32 lowercase hexadecimal digits respectively. The
  exact driver version remains receipt-bound.

Qualification has exactly two class-separated authorities:

- `backend_hardware_evidence.py` verifies release subjects, `SHA256SUMS`, build
  and qualification provenance, the exact provider/target/backend id and
  artifact tree, fresh-process nonces, FullDevice placement, and the absence of
  CPU fallback. It does not prove model token correctness.
- `gpu_correctness_gate.py` projects the matrix from the architecture inventory,
  model catalog, and backend catalog, then validates cold/reuse CPU-oracle and
  GPU receipts/traces for an exact `(provider, device_target, backend_id)` cell.
  It binds the release, executable, plugin, pack, fixture, catalogs, and trace
  bytes. It does not replace placement/resource evidence.

Neither gate can broaden evidence across targets or providers. In particular,
an `sm_89` receipt cannot qualify `sm_75`, and CPU, Metal, HIP, or Vulkan
evidence cannot close a CUDA cell.

## State machine

```text
Initial release state (PublishedInert or LocalTrial)
  -> Qualified
  -> Activated
  -> Revoked
```

`PublishedInert` bytes are signed and public but unavailable to ordinary Auto
or explicit runtime selection. `Qualified` binds exact hardware and release
provenance but has no token-correctness authority. `Activated` additionally
binds the complete correctness matrix and is the only selectable state.
`Revoked` is fail-safe and one-way; it preserves prior bindings for audit while
remaining unselectable.

The activation preparation script validates a distinct Qualified intermediate
projection before deriving Activated. Both transitions may be signed into one
reviewed post-publication catalog epoch; a separately deployed Qualified epoch
is not required. A revoked backend cannot be requalified or reactivated.

## Supported entrypoints

Do not hand-edit provider entries or activation bindings.

```bash
# After the draft build and the approved sync-cdn stage of Release core:
# sign the PublishedInert catalog locally, then review / commit / push.
scripts/prepare-windows-backend-catalog-release.sh vX.Y.Z

# CDN sync and undraft now run in release-core.yml after core-release
# Environment approval. Local escape hatch (same scripts the jobs call):
#   scripts/sync-windows-backend-cdn.sh vX.Y.Z
#   OPENASR_DEPLOY_CATALOG_RUN_ID=<release-core-run-id> \
#     scripts/finalize-core-release.sh vX.Y.Z

# After exact-tag hardware qualification: prepare one reviewed activation epoch.
scripts/activate-windows-backend-catalog-release.sh \
  vX.Y.Z BACKEND_ID QUALIFICATION_RUN_ID [RUN_ID ...]

# Prepare a one-way exact-backend fail-safe revocation.
scripts/revoke-windows-backend-catalog-release.sh vX.Y.Z BACKEND_ID
```

The CDN sync verifies the exact tag and the signed multi-subject build
statement before staging shared payloads once on B2. It holds the draft
mutation lock and does not publish a catalog or release. Catalog preparation writes only the five local
catalog/epoch files; it does not commit, push, deploy, publish, or activate
anything. `release-core.yml` runs the CDN sync and the finalizer after
`core-release` Environment approval. The finalizer only publishes a draft
whose already-deployed catalog exposes the exact initial release entries.
Through 0.2.2 the initial state is `published-inert`. From 0.2.3 it is
`local-trial`, which authorizes only the explicit local self-test path.
The release workflow uses `initial-publication` from 0.2.3 and retains the
earlier `published-inert` deployment transition for earlier releases.

Real-hardware evidence must come from a tag-scoped dispatch of
`.github/workflows/qualify-windows-backend.yml` with exact `release_tag`,
`provider`, `runner_label`, `device_target`, `backend_id`, `model_id`, and
`quant`. The workflow produces attested evidence but never mutates production.

After reviewing and committing the catalog epoch produced by the activation or
revocation script, deployment still requires a separate manual dispatch:

- `.github/workflows/activate-backend-catalog.yml` requires
  `activate:<backend_id>` and the complete qualification run-id set for the
  requested target **and every already qualified or activated target of the
  same release**. The selection step matches existing catalog hardware
  evidence hashes; the gate re-verifies each selected hardware audit and
  attestation, and replays all activated targets' correctness receipts and
  traces against the same source matrix. Missing, expired, or mismatched
  evidence stops the transition; it does not exempt existing targets.
- `.github/workflows/revoke-backend-catalog.yml` requires
  `revoke:<backend_id>`.

Only reusable `.github/workflows/deploy-catalog.yml` writes the public catalog.
For initial release publication it records `deploy-catalog-binding.json`;
the finalizer verifies its tag, orchestrator/deploy run, source commit, catalog
SHA, and signature SHA, then independently compares the live bytes and CDN.
Activation and revocation calls replay their exact transition before the same
deployment seam. Qualification success alone never deploys anything.

For one additional public capability pack, squash the signed change on
main and dispatch `add-capability-pack.yml` with that full commit SHA and
model ID before main advances. This calls the same protected deployment
job with a commit binding in place of a release tag. The parent and
candidate must verify under production keys. Only one new unaliased pack,
the generation time and one epoch increment may differ. Existing models
and GPU entries must remain unchanged. The gate downloads each pinned
file anonymously and checks its size and digest. Both replicas must
serve either exact signed pair. For partial rollout retry the same commit
while it is still main. If deployment tooling needs repair, a single
follow-up squash restricted to the workflow, gate, tests and documentation
listed in `previous_pair` can retry the identical signed pair. A transport
repair on top of the exact pinned credential repair may additionally touch
the EdgeOne script and replica tests. Both intervening catalog pairs must
match the candidate byte for byte. Retry transient project lookups only
before local binding. A failed upload requires checking both sites. Dispatch
with the new main SHA. Both signatures and all live-state checks still
apply. Stop on any other state. Never lower the epoch.
This operation does not authorize a binary release or GPU activation.

### Historical backend lookups

Each published provider/ABI/target row retains its ID, minimum CLI and
driver requirements, and payload. Published rows may advance through the
evidence-backed activation and revocation workflows. A release with different
payloads uses a distinct host ABI. Older clients resolve all rows matching
their provider and ABI before selecting a device target, so adding a row
with a higher minimum version on the same ABI also breaks those clients.
PR CI compares against the base catalog. Deployment compares against both
live, signature-verified catalog replicas and requires a higher epoch for
changed bytes. The released-binary doctor gate still checks model registry
initialization.

Issue #493 predates these checks. Core 0.2.0 replaced the same 21 slots used
by Core 0.1.41 and raised their minimum CLI version. The one-time recovery
anchors the displaced and restored slots to their known content digests.
Every other field retains its current value. Any drift in the displaced
slots, including qualification or revocation, blocks the recovery. The
0.2.0 payloads and the later ABI entries stay intact.

Use an isolated `OPENASR_HOME`, an offline file URL, and the public local
development key to exercise lookup with both released hosts before planning
any publication. An expected `published-inert` rejection confirms lookup
reached eligibility, with GPU execution still gated. Check the historical
payload URLs and independently verify Windows provider query behavior on
both releases. See [Historical lookup recovery](../../cloudflare/catalog/README.md#historical-lookup-recovery-493)
for the one-time signed repair and the separate legacy China mirror.

## Local contract checks

```bash
python3 -m unittest discover -s tooling/release-manifest -p '*_test.py'
python3 tooling/release-manifest/backend_catalog.py --help
python3 tooling/release-manifest/backend_hardware_evidence.py --help
python3 tooling/release-manifest/gpu_correctness_gate.py --help
```

`backends-manifest.json`, its signing script, whole-engine Windows GPU
sidecars, and the Desktop legacy kernel store/loader are retired authority.
They must not be restored as a fallback release or activation path.

### Reviewing a Windows backend reference

A protected source change selects exactly one complete original release per
target in `backend_reuse.json`. Use `source` (plain version), `source_commit`
(peeled annotated tag) and `review` (null until evaluated). Keep prior rows so
channel checks can reproduce their decisions. For a changed recipe, the
maintainer reviews the original and candidate build inputs and independent
test logs. The reviewed record describes those tests. It is not a device
attestation and cannot substitute for code review, build provenance or signing.

1. From a clean candidate checkout run
   `python3 tooling/release-manifest/hosted_backend.py digest 0.2.4` with the
   pinned workspace version. This hashes tracked inputs except the policy
   itself, normalizing workspace versions. Record the full commit ID with the digest.
2. Run the candidate neutral CLI on CUDA, HIP and Vulkan devices against the
   original signed catalog. Check actual GPU use, successful local check and
   transcription, a second offline run with the verified installation, and
   rejection of a modified disposable copy. Keep private logs outside Git.
3. Record `inputs_sha256`, `host_abi` (fingerprint) and `runs` under `review`.
   Each provider has one sanitized `receipt` and its `sha256` over
   `backend_catalog.json_bytes(receipt)`. The receipt binds the input digest,
   source commit, target version, exact backend ID, plugin and archive hashes,
   device, driver, tested executable, transcript and log hashes, and all five
   passed checks. See `backend_reference.validate_review` for the strict schema.
   Review original logs against the receipts. Never include private paths,
   transcript text, credentials or device serial numbers.
4. After the separate release approval, the two tag commits, signed live
   catalog, original statement, staged host and released host are checked
   independently. The reference never changes the source qualification subject.
   The finalizer checks every original qualification signature and re-hashes
   both releases. A reference must contain no new Windows GPU payloads.

A source revocation, a changed live pair, a missing payload, or a changed
reviewed input requires investigation. Do not regenerate receipts from a new
digest without retesting the affected build.

### Keeping a device review across delivery-only changes

For a later commit of the same target version, set the optional
`review_commit` alongside `source_commit` to the full Git commit ID
whose input digest the three receipts already contain. Keep the original
review and receipts intact. Fetch the complete history before validation.
Without this field, the review must still match the target directly.

The verifier recomputes the reviewed digest from that ancestor and compares
both Git trees. Only content edits to existing regular files named in
`backend_reference.REVIEW_ONLY` qualify. These cover catalog delivery,
the review helper and its tests, selected documentation and the policy
itself. Review the complete diff before tagging. A mode change, addition,
deletion, rename or unlisted path requires fresh evidence. In particular,
changes to the CLI, embedded help, build workflows, lockfiles, native code,
signed catalogs or host ABI cannot use this exception.

The target retains its own recipe digest. The original source release,
attested hosts, signed assets, live catalogs and qualification checks
remain mandatory. Never rewrite a receipt to match a later digest.
