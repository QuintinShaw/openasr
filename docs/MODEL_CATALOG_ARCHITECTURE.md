# Model Catalog, Registry, and Distribution

This note defines the current model-distribution catalog ownership chain, the
`openasr pull` install mechanics, and the local registry cards. For user-visible
qualification boundaries, see [Known Limitations](KNOWN_LIMITATIONS.md).
For the transition from a core model-family integration to a staged or
public-ready release candidate, start at
[Model Onboarding, Step 5](MODEL_ONBOARDING.md#step-5--choose-the-integration-scope-and-close-the-release-handoff).

## Invariants

- OpenASR ships zero model weights in the app or CLI distribution. The desktop
  bundle carries the sidecar binary and registry/catalog metadata only.
- `openasr-core::pull` is the only download/install engine. The CLI, daemon,
  and desktop Models page call into that path; the webview never downloads
  artifacts directly.
- No silent downloads. `serve`, API transcription, `doctor`, the shared
  resolve path, and default tests never download models. The CLI `transcribe` /
  `live` handlers install a missing model only through a visible consent prompt,
  and fail closed when non-interactive or `--offline`; tests stay offline by
  passing `--backend mock`.
- A downloaded pack must be verified before execution: HTTPS catalog pack URL,
  pinned pack URL validation, size/sha256 match, Rust GGUF preflight, runtime
  source validation, then same-directory atomic rename into the installed pack.
- Public catalog entries require a public-listing gate. License metadata labels
  user-visible behavior; gated/vendor models require pull-time link-out UX
  rather than silent re-hosting.

## Ownership Chain

The catalog has three tiers:

1. Human-edited publishing catalog:
   `tooling/publish-model/models-core.toml`,
   `tooling/publish-model/models-publish.toml`, and the shared series taxonomy
   `crates/openasr-core/catalog-series.toml`.
2. Generated artifacts:
   `model-registry/catalog.json`, per-model cards under
   `model-registry/models/*.toml`, and the published Hugging Face model cards.
3. Consumers:
   core registry/catalog parsing, `openasr pull`, daemon catalog/local/pull
   endpoints, desktop Models install, and website catalog rendering.

The human-edited file is the source of truth for model identity, upstream
source, import subcommand, destination HF repo, model size token, registry id,
license fields, quantization set, and recommended quant. Series aliases,
member sizes, and default sizes live in
`crates/openasr-core/catalog-series.toml`; core resolution and the publish
catalog reader both consume that same taxonomy. Generated files must not become
independent truth. If a generated catalog or registry card drifts from the
publishing catalog, regenerate it from the publishing pipeline instead of
patching the generated file by hand.

## Generated Catalog

`model-registry/catalog.json` is the machine-readable pull catalog. It keeps
`schema_version = 1` and a flat `models[]` array. Each entry carries an explicit
`kind`: `asr-model` for transcription models, `translation-model` as a reserved
forward-compatible taxonomy for possible standalone translation packs, or
`capability-pack` for auxiliary packs. The current authored registry and signed
catalog contain no `translation-model` entries, and open core has no text-to-text
or realtime translation runtime/API. If that kind is implemented in the future,
entries carry explicit `source_langs` and `target_langs` metadata and remain
separate from capability packs so their licenses, revisions, quantization choices,
storage/memory budgets, and release gates are explicit. Capability packs also carry `capability = { feature, role }` — for example
`speaker-diarization` (`speaker-embedder` | `speaker-segmenter`),
`punctuation` (`punctuation-restorer`), and `word-timestamps` (`forced-aligner`).
All entries still carry ids/aliases, license metadata,
public visibility, recommended quant, and per-quant pack entries with pull
tokens, filenames, HTTPS URLs, sha256, size, and performance metadata.

Every `asr-model` also carries `speaker_source = "native" | "external"`. This is
a signed, read-only mirror of the architecture descriptor's
`speaker_segmentation`, not an editorial capability toggle: MOSS is `native`,
and all other built-in ASR families are `external`. Capability and translation
entries omit the field. The catalog generator owns the denormalization and
`embedded_catalog_speaker_source_matches_architecture_registry` prevents a
generated catalog from drifting from the Rust registry. Clients use the field
to preflight Voice ID dependencies without a model-id allowlist.

ASR entries also carry `word_timestamp_source = "native" | "forced_aligner"`,
the signed mirror of `OpenAsrArchitectureDescriptor::word_timestamp_source`.
It states whether the executor can provide usable word anchors itself or needs
the shared Qwen3 forced-aligner pack. Clients combine this with
`speaker_source`: an external ASR with `forced_aligner` must install the
embedder, segmenter, and aligner before file Voice ID starts. Missing or future
values are treated as `forced_aligner`, so clients never skip a correctness
dependency by guessing.

`public` means published/downloadable/importable. It is not the model-market
predicate. The Rust market-list helper is `CatalogModel::is_market_listed()`,
defined as `public && kind in {asr-model, translation-model}`; capability packs
may be `public:true` so they can be pulled/imported while staying out of ASR
model listings. UI consumers must partition the market by `kind`; if translation
packs are implemented and published in the future, they must not appear in the
default ASR model selector. There are no such current installable items.

The catalog is consumed by `openasr pull <id>:<quant>` and by bare
`openasr pull <id>`, which resolves to the recommended quant. Current ASR models
and public capability packs are pullable by digest-verified catalog entries.
Although the signed schema can represent `translation-model`, publishing and
runtime dispatch for that reserved kind are intentionally fail-closed until an
open-core text-to-text implementation and its release gates exist.

Local registry cards under `model-registry/models/*.toml` remain the local model
metadata surface for list/config/API-id validation and native pack selection.
They are related to the catalog but do not authorize an implicit runtime fetch.

A model can be staged in `tooling/publish-model/models-core.toml` before any
public artifact exists. While a source entry is not `release_public`, it must not
enter the signed public projection: a real `.oasr` pack has to be built, its
sha256/size sidecars generated, the Hugging Face revision recorded, and
the public-listing gate has to pass first. The pack must embed the upstream
license file and the OpenASR `NOTICE.openasr.txt` modification notice declared by
the publish metadata. `regenerate_all.sh --check` supports a source-only staged
state by warning that no generated `catalog.json` entry exists yet. To promote a
staged model to a full-catalog entry, build its pack under
`tmp/publish/<id>/packs/`, run
`python3 tooling/publish-model/scripts/materialize_result_sidecars.py <id> --quant <quant>`,
record the Hugging Face revision in `tmp/publish/<id>/hf_revision.txt`, then run
`tooling/publish-model/scripts/regenerate_all.sh <id>`. Do not pass `--public` or
add `release_public = true` until the public-listing gate passes.

DiariZen Large-s80-md-v2 is a public fp16-only capability pack with
`license_class = "noncommercial"`. Its signed entry records the pinned upstream
checkpoint, immutable Hugging Face revision, sha256 and size. Every pull surface
must require explicit CC BY-NC 4.0 acceptance; catalog visibility alone never
authorizes a download or runtime activation. segmentation-3.0 remains the
permissive default external segmenter.

## Local registry cards

The local registry is the TOML card set under `model-registry/models/*.toml`. The
cards are local metadata only; they do not install artifacts and do not authorize
any implicit runtime fetch. They back `openasr list`, config / default-model
validation, API model-id validation, `openasr pull` catalog
validation/resolution, and native model-id / family / variant selection for local
`.oasr` packs. `variant.*` is local pack-selection metadata (`model[:tag]`), not
remote artifact routing. The committed card set (one or more per bundled family
plus capability packs) is the source of truth — read
`model-registry/models/` rather than maintaining a duplicate list here.

## Pull and install mechanics

`openasr pull` is the explicit, user-initiated install path for published packs.
The same core pull engine backs three surfaces:

- CLI: `openasr pull <id>:<quant>` (or a bare `<id>` for the recommended quant).
- Daemon: `POST /v1/models/{id}/pull`, `GET /v1/models/pull/{job_id}`, and the
  pull SSE endpoint. `GET /v1/models/pulls` (operator-only) lists all
  currently non-terminal jobs -- read-only, so a client that lost its
  in-memory job list (e.g. the desktop shell after a daemon restart) can
  rediscover in-flight downloads without re-triggering them.
- Desktop: the Models page installs through the local daemon, never from the
  webview.

Pulling a published `capability-pack` (e.g. `redimnet2-b6-cn:fp16`) does not
change the default ASR model. The reserved `translation-model` kind has no current
published entries or runtime. `openasr transcribe
--diarize` is explicit consent for the CLI to install a missing required
`speaker-diarization` capability pack before the fail-closed capability check.
Recording-level Voice ID is file-transcription-only. The default CLI
`transcribe` / `live` flow installs a missing ASR model only with a visible
consent prompt (or fails closed when
non-interactive / `--offline`);
`serve` and the shared resolve path never execute downloads. The pull path is
fail-closed: HTTPS-only catalog pack URLs, size/sha256 checks, GGUF preflight,
runtime-source validation, and a same-directory atomic rename are required before
a pack counts as installed, and untrusted catalog pack filenames must be
relative basename-only `.oasr` targets. Re-pulling an already-installed pack
skips the download when the content-addressed object matches the catalog
SHA-256, then re-runs the pack verifier and refreshes the install record. A
catalog filename alone is not identity; an unsealed object whose bytes do not
hash to the catalog digest is fetched again rather than trusted.

For the local file Voice ID pipeline, ReDimNet2-B6 is required for the default
capability probe on both `speaker_source` values. An explicit WeSpeaker ResNet
preference is a parallel optional embedder, not a substitute for that probe.
An `external` ASR additionally needs the default segmentation-3.0 pack and,
when its `word_timestamp_source` is `forced_aligner`,
Qwen3-ForcedAligner-0.6B; a `native` model such as MOSS does not need either
attribution dependency. The public `diarizen-large-s80-v2` capability pack
(`license_class = "noncommercial"`) can replace segmentation-3.0 behind the same
segmenter interface once explicitly accepted, and never auto-installs without
license-linked consent.

The public anonymous distribution path is exercised by
`tooling/public-hf-e2e/run.sh` and the manual/scheduled `public-hf-e2e` workflow,
which pull a real public pack into an isolated `OPENASR_HOME` and transcribe with
the native backend (kept outside push/PR CI because it downloads and runs real
models). Local development / benchmark workflows may stage artifacts under
`./tmp/` with provenance recorded (source identity, revision/path, SHA256, size,
mirror endpoint if used); do not commit downloaded artifacts.

## Hosting: Cloudflare Catalog Endpoint

The signed **public** catalog projection is hosted on OpenASR's own host,
`catalog.openasr.org` (a Cloudflare Worker + Static Assets under
`cloudflare/catalog/`), not on Hugging Face — Hugging Face hosts model **weights**
only, and the HF catalog repo is no longer required to serve clients. Only the
`public:true` projection (`catalog.public.json`) is hosted; staged `public:false`
entries are never exposed. Public capability packs remain in that projection
because `public` is the download/import gate, not the ASR market-list gate. The
catalog's URLs stay pinned to `huggingface.co` as
the signed, canonical *identity*; `transport::catalog_transport_urls` chooses
only the fetch *host* from `https://catalog.openasr.org` and
`https://catalog.openasr.cn` (the EdgeOne Makers replica). Environment
mode honors `OPENASR_CATALOG_ENDPOINT` as a single-host pin; otherwise both
hosts are raced, with region preference determining order. Threaded consumers
can use `load_model_catalog_with_transport` with a request-local
`CatalogTransportPreference::{Global, China}` instead of changing process
environment variables. These explicit preferences race both allowlisted hosts
and leave catalog identity, signature verification, epoch enforcement, and
cache/fallback behavior unchanged. The signed
`catalog_url` is always `https://catalog.openasr.org/v1/catalog.json`; swapping
the fetch host needs no re-sign. This is independent of `HF_ENDPOINT`, which
routes weight downloads only. A release stages the same public pair on Cloudflare
and EdgeOne. Both endpoints must serve those exact bytes over HTTPS before
the release workflow records a successful deployment. EdgeOne serves the
signed bytes directly without fetching from Cloudflare.
Signing stays local (the seed never enters CI).

## Cache And Rollback Boundary

The catalog cache is a signed fetch-on-error fallback. On a successful HTTPS
fetch, OpenASR fetches the adjacent `catalog.signature.json`, verifies the
Ed25519 signature against the built-in OpenASR catalog key, rejects catalog epoch
rollback, validates the catalog, and writes the exact validated contents to
`$OPENASR_HOME/catalog.json`. It also caches
`$OPENASR_HOME/catalog.signature.json` and records the highest accepted epoch in
`$OPENASR_HOME/catalog.epoch`.

If the next HTTPS fetch fails, OpenASR attempts to load only that signed local
cache. If the signed local cache is also unavailable, it falls back to a catalog
snapshot **embedded in the binary** at build time (`include_str!` of the committed
PUBLIC projection `catalog.public.json` + `catalog.public.signature.json` — never
the full catalog, so no staged `public:false` entries ship), verified through the
same Ed25519 signature and anti-rollback epoch checks and scoped to the default
catalog (an explicit `OPENASR_CATALOG_URL` override is honoured, not replaced).
This guarantees a fresh, fully offline install still shows the verified model
list; because every installer ships the sidecar binary, the offline catalog is
bundled transitively with no per-installer packaging. The embedded snapshot is
kept current by the catalog drift and bundled-signature CI gates. Current trust
comes from HTTPS, signature verification, anti-rollback epoch checks, schema
validation, pinned immutable pack URLs, sha256/size verification, Rust GGUF
preflight, runtime-source validation, and atomic install.

A LOCAL (`file://` or bare filesystem path) `catalog_url` override -- CLI
`--catalog-url`/`OPENASR_CATALOG_URL`, the server's equivalent, or the CLI's
repo-checkout auto-discovery of `model-registry/catalog.json` with no override
set -- goes through the same signature/schema/anti-rollback pipeline as an
HTTPS catalog: there is no unsigned local path. Trust roots are chosen from
the *identity a signature is checked against* (`catalog_security::classify_catalog_identity`),
not merely from how the bytes were read:

- A production (`https://`) identity -- including the repo-checkout
  auto-discovery of `model-registry/catalog.json`, which is verified against
  the canonical `DEFAULT_CATALOG_URL` identity, not its incidental local path
  -- accepts **only the production key**. A widely-known dev key must never
  be able to stand in for the canonical production catalog just because a
  malicious CWD happens to contain a `model-registry/catalog.json` +
  `catalog.signature.json` pair.
- Any other (local) identity -- i.e. an explicit `file://<path>` override via
  `--catalog-url`/`OPENASR_CATALOG_URL` -- additionally trusts a public,
  non-secret **local-dev signing key** (`openasr-catalog-local-dev-v1` /
  `LOCAL_CATALOG_DEV_SIGNING_KEY_SEED_HEX` in
  `crates/openasr-core/src/catalog_security.rs`). That key carries no
  confidentiality (whoever supplies a local catalog file already controls its
  contents); it only forces every local catalog through real
  signature/sha256/catalog_url verification instead of a bypass.

A signature is bound to the exact catalog_url identity it was issued for (an
HTTPS URL for a production catalog, or the literal `file://<path>` for an
explicit override) -- copying a signed local catalog to a different path/URL
does not carry its signature with it.

A local-dev-key-verified catalog also never touches the shared, cross-source
anti-rollback epoch floor in `$OPENASR_HOME/catalog.epoch` (neither reading it
as a floor nor writing to it): that floor exists to protect genuine production
distribution channels (HTTPS, the on-disk signed cache, the embedded offline
snapshot) from a stale re-serve, and the dev key's self-signed preview content
has no such channel to protect -- letting it participate would let one
locally-signed catalog with an inflated epoch permanently brick every
subsequent production catalog load until `catalog.epoch` was deleted by hand.

To preview local/staged catalog edits (e.g. after `regenerate_all.sh`) without
the real production signing seed, run
`tooling/publish-model/scripts/sign_local_catalog.sh` to sign a dev copy bound
to an explicit `file://<path>` identity, then load it with
`OPENASR_CATALOG_URL=file://<path>` (the repo-checkout auto-discovery path no
longer accepts the dev key, since it asserts the production identity). Never
commit a dev-signed manifest over the committed, production-signed
`catalog.signature.json`.

## Forward Compatibility

Each catalog model carries a `min_cli_version`. A model that requires a newer
OpenASR than the running build does **not** fail catalog loading and is **not**
hidden: the whole catalog still loads, and the model is surfaced via
`CatalogModel::availability()` as `RequiresUpdate` so the model market can list it
with an "update to use" badge. Actually pulling such a model is refused at resolve
time with a clear "requires OpenASR >= X" error rather than downloading a pack the
build cannot run. Only a malformed `min_cli_version` (not a merely too-new one) is
a catalog validation error.

## Consumer Rules

- Consumers resolve models through catalog/registry APIs; they do not hand-edit
  catalog truth.
- Download surfaces are explicit only: `openasr pull`, daemon pull API, and the
  desktop Models install path.
- Runtime surfaces accept local `.oasr` paths and fail closed on remote URLs,
  directories, invalid extensions, missing files, invalid runtime metadata, or
  invalid tensor/layout preflight.
- `hf-mirror` may be a transport fallback during publishing workflows, but it is
  never a trust anchor for client-side execution.
