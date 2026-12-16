# Signed catalog delivery

OpenASR signs the identity `https://catalog.openasr.org/v1/catalog.json`.
Clients check the Ed25519 signature, SHA-256 and monotonic epoch on every load.
Model weights stay on Hugging Face and ModelScope. An offline client can use a
verified local cache or the snapshot bundled with the release.

| Host | Role | Provider |
| --- | --- | --- |
| `catalog.openasr.org` | Canonical identity and global delivery | Cloudflare Worker with static assets |
| `catalog.openasr.cn` | China delivery from Core 0.2.3 | Tencent EdgeOne Makers with the signed pair embedded in an edge function |

Both hosts use the same request handler. `GET /v1/catalog.json` and
`GET /v1/catalog.signature.json` return the exact committed public bytes.
`OPTIONS` serves CORS preflight. Other paths and methods are rejected.
Responses cache for 300 seconds.

The client races both approved hosts by default. To pin China delivery, set
`OPENASR_CATALOG_ENDPOINT=https://catalog.openasr.cn`. Clear any previous
host override when upgrading. An invalid pin uses the canonical endpoint only.
Earlier binaries retain their original host list. The legacy deployment
remains separate and receives no updates from this workflow.

## Local checks

Run these commands from the repository root with Node.js and npm installed.

```sh
python3 tooling/publish-model/scripts/check_catalog_consistency.py
npm ci --prefix cloudflare/catalog --ignore-scripts
npm --prefix cloudflare/catalog test
```

To compare a deployed release with its checked-out signed pair, run

```sh
scripts/verify-catalog-endpoints.sh model-registry/catalog.public.json \
  model-registry/catalog.public.signature.json
```

## Release and recovery

The release, activation and revocation workflows call
`deploy-catalog.yml` after their respective gates. Merging a branch or
building a draft does not publish a catalog. The deployment job uses
`CLOUDFLARE_API_TOKEN` and the main-only `catalog-cn` environment. Store
the Makers API token in its `EDGEONE_PAGES_API_TOKEN` secret and the
existing direct-upload project ID in `EDGEONE_CATALOG_PROJECT_ID`.
The EdgeOne API uses the China site. The existing project uses the
`overseas` acceleration area. Changing its area requires a separate
provider-side operation. No signing key is used in CI.

The providers deploy independently. If either update fails, keep the
release unpublished and check both hosts against the approved files.
The verifier requires HTTP 200 without redirects on fresh and ordinary
URLs. It retries past the cache lifetime. Fix the provider or credential
and rerun the failed deployment for the same approved revision if it
is still current. An interrupted run may have made a higher epoch visible
on one host. Never roll either host back to a lower epoch. If the approved
pair itself must change, sign the corrected public projection at a higher
epoch and use the normal release or revocation workflow. A successful
binding requires both hosts to match.

### Historical lookup recovery (#493)

The one-time repair restores 21 exact published-inert 0.1.41 entries. It
replaces the known 0.2.0 metadata on their shared ABI while preserving all
other catalog content. Qualification and execution restrictions still apply.
The original 0.1.41 public catalog and its detached signature are the
`model-registry/catalog.public{,.signature}.json` files from
`493d0f31e96d9c99a7c7279fa0884164cf312641`.

In an isolated worktree at current main, generate unsigned full and public
candidates from the production-signed registry and the archived pair.

```sh
python3 tooling/release-manifest/preview_backend_catalog_0493.py prepare \
  --registry-dir model-registry \
  --archive "$archive_dir/catalog.public.json" \
  --archive-signature "$archive_dir/catalog.public.signature.json" \
  --output-directory "$repair_dir"
python3 tooling/release-manifest/backend_catalog.py verify-cdn \
  --catalog "$repair_dir/catalog.public.json" --version 0.1.41
```

Review both candidates before copying the generated `catalog.json` and
`catalog.epoch` to `model-registry/`. After separate authorization, use the
normal local `tooling/publish-model/scripts/publish_catalog.sh` signer.
Verify the signed repair against the pre-repair revision with
`bash scripts/gate-backend-catalog-compatibility.sh verify-recovery HEAD` before committing the
five registry files. Merge the registry repair as a dedicated commit so
the deployment can identify its exact signed baseline. Finish the repair
before attesting a later release candidate that will use that catalog for
hardware qualification.

On that protected main revision, dispatch **Release core** with
`stage=recover-0493`, `version=0.1.41`, and the SHA-256 of the reviewed
public bytes in `recovery_catalog_sha256`.
The required `core-release` approval binds the workflow to that revision.
The workflow verifies both signed projections against the previous revision
and the public transition against both signed live replicas. A changed
replica must accept a higher epoch. An identical already-deployed pair
allows retry after a partial deploy. This workflow does not publish a Core
release.

Retire the recovery stage and its digest exception after the approved signed
pairs are live on all three hosts and both historical Windows hosts resolve
all 21 entries through their normal catalog paths. Keep the repaired catalog
and the ordinary lookup and revocation gates.

#### Legacy China catalog on Aliyun ESA

Core 0.1.41 and 0.2.0 also use `catalog.bug.im`. That hostname has an
independent ESA deployment. For an authorized repair, snapshot **its own**
ordinary HTTPS `/v1/catalog.json` and `/v1/catalog.signature.json` as
`legacy_dir/catalog.json` and `legacy_dir/catalog.signature.json`. Require
HTTP 200 without redirects for both. Generate the legacy candidate directly
from that pair so its existing model and download rows remain intact even
if the current `.org` or `.cn` registry has advanced.

```sh
python3 tooling/release-manifest/preview_backend_catalog_0493.py preview \
  --current "$legacy_dir/catalog.json" \
  --current-signature "$legacy_dir/catalog.signature.json" \
  --archive "$archive_dir/catalog.public.json" \
  --archive-signature "$archive_dir/catalog.public.signature.json" \
  --output-directory "$legacy_repair_dir"
```

An authorized signer signs `catalog.recovery-preview.json` under the
canonical `.org` identity at the epoch emitted beside it. Before upload,
refresh the legacy live pair and check the signed candidate against it.

```sh
python3 tooling/release-manifest/preview_backend_catalog_0493.py verify \
  --previous "$legacy_dir/catalog.json" \
  --previous-signature "$legacy_dir/catalog.signature.json" \
  --candidate "$legacy_repair_dir/catalog.recovery-preview.json" \
  --candidate-signature "$legacy_repair_dir/catalog.signature.json"
```

In the authorized ESA account, confirm the existing EdgeRoutine serving
`catalog.bug.im/*`. Use its existing catalog bundling and deploy only the
approved signed pair to that routine. The retired bundle builder is
`cloudflare/catalog/scripts/build-esa.mjs` at `b5f66f76`. Preserve the
current ESA routes and the separate `dl.bug.im` distribution. After the
deploy, verify the signed pair on both fresh and ordinary legacy URLs.

```sh
bash scripts/verify-catalog-endpoints.sh \
  "$legacy_repair_dir/catalog.recovery-preview.json" \
  "$legacy_repair_dir/catalog.signature.json" --legacy
```
