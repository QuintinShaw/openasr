# Runtime ownership and atomic model activation

Status: software contract implemented in main; release
acceptance remains blocked on the real-host provider matrix described below.

This document defines the cross-family contract for resident runtime ownership,
physical-memory planning, candidate materialization, and durable model
activation. It complements:

- [Decoder state and native memory planning](decoder-state-memory-planning.md),
  which defines semantic state shapes and physical admission;
- [Runtime source preflight](runtime-source-preflight.md), which defines the
  one-open immutable source proof; and
- [Model-family lifecycle](model-family-lifecycle.md), which defines the
  architecture inventory and shared/family boundary.

The live Rust inventory, backend ABI, and tests remain the implementation
authority. This document now serves as both the governing contract and the
release checklist for the transaction from a verified pack and execution intent
to one admitted resident owner and one durable active model selection.

## Accepted completion program

The remaining work completes the release and real-host portions of this
contract. Existing HTTP ownership snapshots and deterministic tests are strong
diagnostics, but they are not a substitute for the artifact-bound ownership,
pressure, capability, and product gates defined here.

### Orthogonal artifact and capability state

Publication is not a linear state enum. It is the product of two dimensions:

- artifact state is `compiled` or `published` and is proven by immutable release
  subjects, hashes, checksums, and attestations;
- capability state is `qualification_only`, `activatable`, or `revoked` and is
  derived from signed capability/catalog state plus complete exact-cell
  receipts.

Architecture inventory describes code and topology; it is not the mutable
publication authority.

A qualification manifest may contain only the release subject, binary/plugin/
vendor hashes, host ABI, provider target, attestation, and immutable download
locations. It carries no activation modes and never enters ordinary runtime
candidate generation.

Each exact cell has one collision-free release asset named
`openasr-<version>-qualification-<provider-target>.json` (bundled Vulkan uses
its already provider-qualified `vulkan-windows-*` target without repeating the
provider). Its detached signature binds the identical basename at
`https://dl.openasr.org/core/v<version>/`; a mirror may transport those bytes,
but cannot change their canonical signed identity. CI compiles only unsigned,
inert manifests after the successful provenance action emits its exact Sigstore
bundle. The production catalog seed remains local; one fail-closed maintainer
command signs every cell on the draft release, uploads only detached signatures,
then re-downloads and verifies every published pair.
The CI upload paths, local signer, and final `draft -> published` transition
share one atomically-created, nonce-owned draft-release lock asset. A stale lock
fails release completeness; no manifest may be replaced concurrently with
signature creation or publication. The finalizer reconstructs the exact cell
set from backend packs and re-verifies every manifest/signature, referenced byte,
and provenance subject while holding that lock. The shared Rust verifier,
not only the generator script, rechecks the release version, host artifact,
provider/target plugin name, content-addressed vendor name, provenance bundle,
and canonical CDN/GitHub URLs before either signing or qualification loading.

On Windows, `artifacts.binary` binds both the exact `openasr.exe` member and
the attested release ZIP that contains it. The ZIP also carries a signed
unpacked-byte total and canonical tree digest, so qualification rejects a
correct executable combined with changed or extra companion DLLs. Plugin DLLs
and vendor ZIPs use the same signed URL/hash discipline in a qualification-only
content namespace; none is installed into the ordinary backend store.

Before qualification succeeds, the ordinary capability-aware runtime catalog
contains no CUDA candidate compatible with the new host ABI. The explicit
qualification runner consumes the signed manifest in an isolated child process
using the exact final release bytes. It refuses the real user home, does not
write ordinary `active.json`, accepts no arbitrary plugin path, and exposes no
Auto or Explicit activation path.

The explicit `__openasr-qualify-backend` parent verifies and prepares the
manifest, then starts the same executable as a fresh
`__openasr-qualification-child` bound to the parent's manifest SHA. The child
re-verifies the production signature, exact host ABI, release-bundle tree,
artifact hashes, and attestations before loading anything. Windows file handles
deny write/delete sharing from the final rehash through provider execution;
directory components reject symlinks, junctions, and reparse points.

Hardware qualification requires both a physical device identity and a PCI
vendor. Windows HIP resolves the adapter by its nonzero LUID through DXGI.
When Vulkan omits the PCI bus address, the child may use a unique, nonzero
physical device UUID from the backend memory domain. The receipt carries
only a digest scoped to the signed manifest. The pipeline cache UUID
identifies a capability target and cannot establish physical identity.
Missing or conflicting hardware evidence still blocks qualification.

GitHub CLI is currently part of the qualification-host trusted computing base
for Sigstore bundle verification. The runner resolves `gh.exe` once to an
absolute non-linked file, holds a deny-write/delete handle, records its version
and SHA-256, passes the signed repository/workflow/source/predicate constraints,
and supplies the signed offline bundle. This is an explicit host-tool
assumption, not an OpenASR artifact correctness proof; replacing it with an
in-process Sigstore verifier may narrow the TCB later without changing the
manifest or capability contract.

### Old-client rejection

An unknown ordinary catalog field is not an old-client gate. The first
capability-aware release must:

1. bump `BACKEND_HOST_ABI_SCHEMA_VERSION` so previous stable clients hide or
   reject every new qualification artifact;
2. carry backend `min_cli_version` into `ResolvedCatalogBackendPull` and enforce
   it during resolve, prepare, and install;
3. set a later public CUDA entry's minimum version to the first
   capability-aware stable release; and
4. run the previous stable binary as a black box and prove the new entry cannot
   resolve, install, or activate.

After qualification, a public CUDA entry binds the new ABI, minimum CLI version,
release subject, artifact identity, and signed capability matrix digest/epoch.
`active.json` remains only an atomic pointer and never substitutes for the
current signed catalog or capability proof.

Legacy-ABI entries require signed tombstone/removal semantics. An offline client
cannot know a tombstone it has not downloaded; this limitation is documented and
does not justify forced networking or phone-home behavior.

### Typed exact-cell approval

`ExecutionCandidate` remains a pure device/placement type. Once the verified
pack, family, quant, topology, candidate, output plan, and reuse plan are known,
the shared `CapabilityApprovalResolver` performs an O(1) typed lookup against an
immutable, already verified in-process `CapabilityApprovalSnapshot` and returns
an `ApprovedExecutionCandidate`.

Only the approved type may enter activation, request dispatch, resident owner/
cache identity, or release-bound receipts. Family code cannot parse provider
names, catalogs, matrices, or approval records.

Approval is checked at four boundaries:

1. catalog resolve/prepare/install validates artifact publication and host
   compatibility;
2. plugin activation validates artifact-level capability proof;
3. daemon boot revalidates current signed catalog, epoch, matrix digest, and
   tombstones; and
4. model activation plus every request candidate generation validates the exact
   family/model/quant/topology/provider/target/plan/mode cell.

Approval epoch and matrix digest partition owner/cache identity. After a
tombstone or epoch change, an old owner cannot be checked out by a new session.
No network access, signature verification, or JSON parsing occurs on the request
hot path.

### Artifact-bound ownership evidence

`openasr.runtime-ownership-receipt.v1` remains the production diagnostic
snapshot for owner/resource/domain/lifecycle/completeness and ledger facts. Its
random redaction key belongs to one service root, so redacted identities are not
compared across daemon starts.

Formal release evidence wraps, rather than replaces, those snapshots:

```text
artifact-bound ownership evidence envelope
|- release / core / plugin / pack / catalog bindings
|- ordered phase list
|- daemon start identity per phase
|- request / activation receipt bindings
|- hashes of runtime-ownership-receipt.v1 snapshots
|- expected transition assertions
`- final result
```

The envelope is not an admission or policy authority. Cross-process continuity
uses pack SHA, artifact identity, phase order, and daemon start identity. Within
one process, request facts, doctor, and plugin activation attestation bind the
raw selected device to the HTTP snapshot's redacted lane identity without
publishing sensitive raw identifiers. The finalizer verifies every referenced
snapshot and receipt hash.

### Deterministic and real pressure gates

Both gates require a causal state transition.

The deterministic race requires:

```text
baseline forecast succeeds
-> broker/native facts change
-> activation reads fresh facts and rejects reserve
-> old durable/live runtime remains
-> staged owners release or quarantine correctly
-> ledger reconciliation matches
```

The Windows real-host gate uses a repository-owned helper that actually commits
and touches memory. It preserves absolute and proportional available-memory
safety floors, refuses to cross either floor, has a hard timeout, runs inside a
Job Object with kill-on-close, cleans up on parent death, continuously checks the
floor, never locks pages, and releases all memory after every terminal path.

A passing real-host sequence requires:

```text
same pack/exact lane is admissible and old runtime is active
-> pressure helper becomes ready
-> native observation crosses the rejection threshold
-> the same candidate fails activation on a fresh observation
-> old durable selection remains unchanged
-> old live runtime completes a real transcription
-> staged owners clean up and ledger reconciliation matches
-> helper exits and available memory/observation recover
```

If the baseline already fails, the helper does not cross the boundary, crossing
would violate a safety floor, the failure identity changes, or cleanup/recovery
is incomplete, the result is `UNAVAILABLE`, `BLOCKED_BY_HARNESS`, or `FAIL`, not
PASS.

### Revocation and safe restart

A downloaded signed tombstone supersedes cached approval. New activations and
sessions cannot enter the revoked lane, and old owners cannot be checked out.
An in-progress native call is not interrupted by unloading its DLL. The daemon
drains it, blocks new work, and restarts onto a bundled approved backend. The
offline client continues to use its last locally verified signed state until a
new state is explicitly obtained.

### Release sequence

The release pipeline has two separately authorized gates:

1. finish the implementation and local/HIP/physical-Vulkan evidence;
2. publish the formal capability-aware release and inert CUDA qualification
   assets only after explicit user approval;
3. run the qualification runner on the external CUDA host using those exact
   published bytes;
4. bind passing receipts to exact capability cells;
5. publish a signed capability/catalog epoch only after a second explicit user
   approval; and
6. activate those cells in the already-published runtime version without
   creating a second binary release.

If qualification fails, the assets stay inert and the code fix enters a later
version.

### Completion workstreams

The coordinated program consists of six workstreams:

1. exact-route Layer 1, capture-aware Layer 2, production-shape four-quadrant,
   and observed graph lifecycle shared by HIP, physical Vulkan, and CUDA;
2. formal real-family `ShortAudioReceipt evidence.v1` production with complete
   logits/token traces and matrix binding;
3. physical Vulkan artifact-bound hardware evidence;
4. packaged Tauri product E2E through public IPC, the production kernel-switch
   transaction, `DaemonSupervisor`, real transcription, persistence, and
   rollback;
5. artifact-publication/capability-activation gates, qualification, exact-cell
   approval, old-client rejection, and signed revocation; and
6. the ownership evidence envelope, finalizer consumption, deterministic race,
   and safe real-host pressure/rollback harness.

## Executive decision

The Windows FireRed failure that motivated this design is not a broker arithmetic
bug. The broker correctly rejected a 5,092,073,216-byte system-memory allocation
when both the policy remainder and the observed budget were smaller. The product
failure is broader:

1. resident runtime ownership was expressed by several family-specific cache
   and actor shapes, so the complete number and lifetime of physical owners was
   not represented by one enforceable contract;
2. the runtime could quote and admit each native allocation safely, but the
   model selection path could not evaluate and stage the complete selected
   route before changing durable state; and
3. desktop and server persisted the requested default model before the new
   runtime had been successfully admitted, materialized, attested, and
   published.

The remedy is not a FireRed special case, a larger memory margin, a global cache,
or a static model-size estimate. OpenASR now uses one standard owner protocol
and one activation transaction while preserving model semantics, backend
memory semantics, thread affinity, and bounded parallelism.

This is a deepening of three existing modules plus one schema upgrade, not four
parallel subsystems:

1. `NativeExecutionServices` and its actor/cache primitives expose one enumerable
   resident-owner protocol;
2. the architecture inventory exposes one backend-neutral resident-footprint
   facet, while `NativeMemoryAdmissionPlan` remains the provider-specific
   physical expansion and admission authority;
3. the existing candidate attempt/journal is the one transaction used by
   offline, streaming, warm-up, auxiliary, and activation paths; and
4. `default_selection` owns a versioned schema and activation commit
   protocol instead of gaining another persistence authority.

Every migration must include a deletion test: once a component enters the new
protocol, source/inventory audits must prove that its old publication, retry,
owner, and persistence path no longer exists.

## Scope

This design covers:

- all live ASR architecture rows and every persistent or request-scoped auxiliary
  runtime, including owners not represented by an ASR inventory row;
- offline transcription, stateful streaming, startup warm-up, serve-batch, and
  explicit default-model activation;
- CPU, Metal, Vulkan, CUDA, and HIP providers when compiled and enumerated;
- host-imported, file-backed, copied backend, graph-private, scheduler, KV, and
  other persistent or transient allocations;
- one `NativeExecutionServices` root and its process-wide physical-memory
  broker; and
- server and desktop state transitions around the open-core runtime.

It does not require one binary to contain all five providers. Every provider
compiled into and enumerated by a host must follow the same contracts.

This design does not change these product policies:

- native execution remains fail closed;
- an exact or accelerated-only request does not silently append CPU;
- memory pressure does not shorten audio, change the model, reduce state
  precision, or alter model semantics;
- an installed model may remain installed when it is not currently activatable;
- the runtime does not silently select another default model; and
- a quote is not a reservation and cannot replace allocation-time admission.

## Design invariants

1. Every resident native allocation has exactly one canonical owner protocol,
   one lifetime, and one physical-memory receipt.
2. Every owner is scoped to one `NativeExecutionServices` root. Only the physical
   broker is process-wide.
3. A runtime owner key includes exact content, source generation, representation,
   component, and execution-lane identity. A family id, path, or coarse `GPU`
   label is insufficient.
4. Thread-affine native contexts are constructed, used, and destroyed on their
   owner thread. Thread identity is enforced by the actor protocol, not copied
   into the reusable logical key.
5. Parallel owner multiplicity is explicit, bounded, and included in the
   footprint contract. Each simultaneous checkout owner has its own instance
   identity, receipt, lease, and drop responsibility.
6. Serve-batch is scheduling inside a serialized owner, not a third owner policy.
   Its retained batch-width runtimes are resident components; active member
   state and slots are session footprint.
7. Model code declares semantic topology, representation requirements, and
   concurrency. It does not estimate provider bytes or implement
   provider-specific admission.
8. Backend code expands semantic allocation intent into physical requests. It
   does not choose models, alter semantic envelopes, or persist product state.
9. For stateful streaming, candidate replay is allowed only before the first
   externally visible semantic output or decision. After that commit frontier,
   the lane is pinned and cross-lane replay/fallback is forbidden.
10. A model selection is not active until its candidate runtime has been
    admitted, materialized, attested, reconciled, durably recorded, and
    atomically published.
11. A failed activation leaves the previous durable selection and active runtime
    unchanged.
12. Static catalog RSS is descriptive product metadata, never authoritative
    admission data.
13. Advisory forecast never replaces the final race-safe reservation.
14. Receipts describe decisions but never become an error-string policy side
    channel.
15. Production family code may
    materialize declared components on demand but may not allocate, retry,
    publish, or fall back through an unplanned family-local JIT path.
16. A persistent graph's raw backend and scheduler handles are covered by the
    same shared native lifetime owners as its runner/cache entry. Runner or
    thread-cache teardown cannot free those handles first, and scheduler
    replacement fails before mutation while any persistent session retains the
    old scheduler.

## Target architecture

The target deepens the existing architecture inventory,
`NativeExecutionServices` owner/cache layer, native admission plan, candidate
journal, and `default_selection` schema. The names below describe responsibilities,
not permission to create parallel registries, brokers, caches, or persistence
systems. Review may refine Rust spelling without weakening the boundaries.

### `RuntimeFootprintContract`

Each architecture descriptor must provide a runtime footprint facet that
constructs a declarative topology from:

```text
VerifiedPack
+ ExecutionCandidate
+ execution intent
+ request/session envelope
```

The contract contains:

#### `ResidentComponentSpec`

A stable description of each long-lived component:

- component id and variant;
- content identity;
- phases in which it remains live;
- sharing scope;
- thread-affinity requirement;
- concurrency policy;
- provider/placement compatibility; and
- dependencies on other resident components.

Examples include a pack-wide loaded binding, encoder runtime, decoder runtime,
shared scheduler, diarization auxiliary runtime, or family-owned immutable host
materialization.

#### `SessionFootprintSpec`

Request/session-scoped state derived from family-owned integer shape oracles:

- KV and cross-attention state;
- streaming state;
- decoder state;
- bounded batching/concurrency contribution; and
- retained versus phase-transient lifetime.

The existing decoder-state topology remains authoritative for decoder state. The
new contract references it rather than duplicating its formulas.

#### `NativeAllocationIntent` in the family facet

The family facet may declare only backend-neutral semantics:

- required representation class, such as persistent weights, mutable state,
  transfer, or graph workspace;
- component dependencies and phase lifetime;
- shape/session envelope;
- sharing and checkout multiplicity; and
- provider/placement compatibility already expressed by execution inventory.

It must not contain provider byte estimates, physical domains, alignment, buffer
chunks, native quote tokens, or CUDA/HIP/Vulkan/Metal/CPU branches.

#### `NativeAllocationSpec` in the ggml/backend adapter

Only the adapter expands a semantic intent for one selected lane into physical
allocation specifications. It derives:

- host import versus copied binding;
- native buffer chunks and alignment;
- physical domain identity;
- scheduler/graph-private claims;
- quote and observation confidence;
- fresh statistics and quote tokens; and
- reservation, reconciliation, trim, and quarantine requirements.

This is a deepening of the existing ggml runtime and
`NativeMemoryAdmissionPlan`, not an allocation table owned by each family.

#### `FootprintConfidence`

Each claim remains typed as exact, conservative upper, provisional, or unknown.
Unknown physical cost is not interpreted as zero and cannot pass admission.
Opaque provider costs require a proven non-zero domain headroom policy.

### `ResidentKey` and `CanonicalResidentOwner`

`ResidentKey` is the reusable logical identity and must include at least:

```text
pack content id
already-open source/mmap generation identity
architecture id
component id and variant
adapter/LoRA fingerprint
representation partition: host-neutral or device-owning
ExecutionLaneKey when device-owning
decoder/session resident span or capacity class
NativeExecutionServices scope id
```

A host-neutral object intentionally has no execution lane. A device-owning object
must have one. `ExecutionLaneKey` must retain provider, stable physical device
identity, placement, and graph backend. Different CUDA/HIP/Vulkan views,
different cards, or different placements do not share merely because they are
accelerators. The key retains the already-resolved full route so a worker can
reinstall exact provider/device selection without enumeration; cache equality
and hashing use the stable route cache identity and deliberately exclude only
registry ordinal.

A stateful streaming session is already pinned to one policy candidate, so its
session request carries a mandatory `ExecutionLaneKey`, not an optional hint.
Seq2seq and CTC drivers copy that same key into every partial and final frame's
execution context. They do not re-enumerate a device or omit the lane on a
direct family decode path. XASR uses the same key for actor-pool checkout,
owner-thread construction, and every later streaming operation, including
warm-up and reset; ambient thread-local device state never creates its key.

A bounded checkout additionally uses:

```text
OwnerInstanceKey = ResidentKey + checkout slot + instance generation
```

Every simultaneously live instance receives its own receipt, lease, health
state, and drop responsibility. Checkout slot is not folded into `ResidentKey`,
because doing so would confuse reusable logical identity with one physical pool
instance. Thread identity is in neither key; the actor protocol enforces
thread-affine construction, use, and destruction.

`CanonicalResidentOwner` owns, in drop-safe order:

1. native runtime, scheduler, graph, actor, `AdmittedHostObject`,
   `SystemMemoryOwner`, or family host object;
2. pack/content handles and `pack_weight_residency` file-backed residency
   handles;
3. host-memory owner leases;
4. device and backend-private reservations;
5. health state: healthy, poisoned, quarantined, or evicted; and
6. a receipt collector.

The owner protocol supports exactly two concurrency policies:

- **serialized actor:** one thread-affine runtime processes commands serially;
- **bounded exclusive checkout:** a declared maximum number of independent
  owners may execute concurrently, and every possible owner is priced.

Serve-batch uses the serialized-actor policy. Its owner thread may schedule many
member sessions and retain several batch-width runtime variants, but these are
respectively session footprint and resident components inside that owner. They
do not create a third physical owner protocol.

This standardizes keys, leases, publication, eviction, poison, and drop without
forcing all models into one actor implementation.

The resident registry belongs to its `NativeExecutionServices` root. A global
resident cache is forbidden because it would join unrelated CLI, server,
embedded, and test-host lifetimes. The process-wide broker remains global because
all roots consume the same physical memory.

Sealed store opens share one `Arc<Mmap>` per digest and strong file identity.
The process registry holds only weak references: it cannot extend a mapping's
lifetime or share a mutable session across service roots. Each activation pins
its forecast or committed binding. The broker charges that exact mapping once,
even across cohorts. A distinct mapping or device buffer pays its own charge.

A `SealedModelCache` publishes immutable host state when its build completes.
Cancelable peers need not wait for inference. Eviction invalidates outstanding
tickets before detaching the model and paired sessions. `SessionPool` retains
bounded exclusive checkouts; `SharedSessionPool` serializes commands where the
auxiliary policy requires a single owner. Native objects stay on their owner
thread through teardown.

### Candidate admission and publication

`run_execution_candidate_attempt` owns the reservation and cache journal.
Offline, streaming, warm-up, auxiliary preparation, and default-model
activation follow the same ordering:

1. **Prepare** constructs an immutable plan from the verified, already-open pack.
   It performs no native allocation.
2. **Resolve** obtains the ordered candidate list from
   `ExecutionPolicyResolver`. Exact and accelerated-only intents retain their
   existing fail-closed behavior.
3. **Quote and reserve** obtains fresh backend facts and atomically reserves all
   known physical domains. A frozen complete footprint may reserve its
   phase-aware peak; otherwise only components and checkout instances already
   declared by the prepared topology may use JIT owner admission, with existing
   live leases remaining authoritative.
4. **Materialize staged owners** builds mutable owners without publishing
   them to a shared registry. Immutable host models are independent of this
   candidate and can already be reused.
5. **Attest and reconcile** runs the minimum legal warm graph or first required
   compute, verifies provider/placement, and reconciles provisional growth.
6. **Commit** publishes owners and cache entries only after every required check
   succeeds.
7. **Rollback or quarantine** destroys staged owners in reverse construction
   order. A may-have-mutated native failure quarantines rather than falsely
   refunding memory.
8. **Fallback** advances only for the typed failures authorized by execution
   policy.

A dry-run footprint query may reuse Prepare and Quote for product guidance. It
must report that it is advisory: no reservation exists and external/native state
may change. Activation always repeats fresh quote/reserve and remains the final
authority.

For stateful streaming, buffered input may be replayed on another typed candidate
only until the first externally visible semantic output or decision commits the
lane. Raw PCM arrival is not itself the frontier. After commit, replay and
cross-lane fallback are forbidden.

Production family code must not construct any component, checkout instance,
cache entry, retry, or fallback absent from the prepared topology. Declared components may
still be materialized on demand for request-dependent shapes; “planned” does not
mean “eagerly allocate everything.”

### `DiagnosticReceipt`

Every activation attempt produces bounded, production-safe structured receipts:

- `PackPreflightReceipt`: content, architecture, route, and proof result;
- `CandidateReceipt`: candidate order, lane, capability basis, and typed result;
- `RuntimeFootprintReceipt`: component/resource id, allocation kind, domain,
  requested/peak/retained bytes, confidence, raw native observation, quote token
  generation, reuse/materialization, reconcile result, and quarantine;
- `ActivationReceipt`: selection generation, old/new identity, transaction
  stage, fallback chain, and commit/rollback outcome.

Receipt fields must be machine-readable and stable. They must not expose secrets,
raw model bytes, local audio metadata, or unnecessary local paths. The server may
retain a bounded ring for local diagnosis. UI and logs receive summaries; policy
uses typed values directly and never parses receipt text.

Owner receipts must make this query possible:

```text
For one physical-domain committed total, list every live owner and its
content/component/lane/allocation-kind contribution.
```

That query is required to turn the FireRed duplicate-owner hypothesis into a
confirmed or refuted finding.

## Atomic model activation

### Resolved baseline defect

The baseline server and desktop persisted requested selection before a path-only
runtime rebind. That sequence could leave durable selection, in-memory binding,
and UI state describing different models.

Production model routes no longer call the legacy path-only rebind. Set-default
enters the transaction below; deletion commits V2 `Unset` before a non-fallible
active-slot clear; Desktop is a daemon delegate. On startup, durable V2 is only
requested intent: the fresh `ActiveRuntimeSlot` remains unavailable until the
same transaction reverifies, reserves, warms, attests, reconciles, validates the
unchanged durable record, and publishes the process-local identity.

Resident readiness follows the same transaction boundary. The process-wide
idle tracker grants an exclusive unload claim only after one complete idle
epoch; session/activity enter and that claim are serialized, so a new request
cannot start after the reaper observed zero activity but before owner teardown.
Warm state is keyed by attested pack content identity plus the process-local
runtime generation, not by one global boolean or path. Activation holds an
activity guard across verification through live publication, advances the
generation immediately before candidate warmup, and does not advance it again
after the candidate has proved resident. Consequently candidate warmup cannot
make the old pack look resident, rollback cannot publish the candidate, and a
successful boot reactivation retains both its worker warm state and exact
`model_resident` receipt.

Qwen3-ASR's native first-compute probe runs through streaming warmup. On an
eligible direct discrete GPU lane, warmup and subsequent streaming decodes
with the same owner key use the unified encoder/decoder owner and share one
pack-wide weight binding. Bypassing serve-batch does not select a split owner.
Adapter requests and requests using the serve-batch engine retain their
separate owner paths. Each warmup, partial, and final starts fresh logical
decode state, even when reusing native bindings and graph storage. Lane
eligibility and memory admission are unchanged.

### Default model activation

Server activation guards staged residency until durable commit:

1. acquire an activation barrier and reject or drain activity according to the
   existing session policy;
2. resolve and verify the installed pack to `VerifiedPack`;
3. reserve the resolved plan, stage the runtime, and attest the exact execution
   identity before publication;
4. prepare one versioned durable `ActiveModelSelectionV2` record;
5. atomically persist that record;
6. perform an in-memory publication designed to be non-fallible after durable
   commit; and
7. release the previous runtime only after publication.

`ActiveModelSelectionV2` is a versioned schema upgrade inside
`openasr_core::default_selection`, not a new selection module or parallel
authority. Its reader preserves the existing semantic result:

```text
Installed | NotInstalled | Unset
```

`NotInstalled` is a valid persisted user intent. It is not cleared, silently
replaced, or converted into automatic selection. The V2 record is the durable
source of truth and includes:

- selection generation;
- pack content identity and logical pull identity;
- architecture and quant preference;
- execution intent or exact route preference; and
- schema/version information required for recovery.

The existing `config.json` and default pointer may be written as compatibility
projections for one migration window. They must no longer be independent sources
of runtime truth.

Ordinary CLI resolution and the no-selection last-resort model lookup are
read-only and must never write V2. Model pull/install must not automatically set
the default. If CLI exposes an explicit activate/set-default operation while a
daemon owns the service root, it delegates to the daemon activation transaction;
it does not bypass admission or write the record directly.

Failure semantics are strict:

- failure before durable commit: publish nothing, preserve the old durable record
  and runtime, and release/quarantine staged owners correctly;
- durable write failure: do not publish the staged runtime;
- durable replacement uses the existing `atomic_file` primitive with one
  same-directory private staging file that is fully written and synced before
  replacement. On Windows the replacement path must retain
  `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` semantics;
- durable commit and in-memory publication are two recoverable states, not one
  magically uninterruptible instruction. If the process is killed after record
  replacement but before pointer exchange, the next process treats V2 only as
  the requested selection, reverifies, and reactivates it. It never claims that
  a previous process's runtime is still active;
- V2 defines a single-writer activation barrier, record validation/checksum,
  failpoints before and after replace, and rules to ignore or clean orphaned
  staging files. Startup must observe either the old complete record or the new
  complete record; best-effort parent-directory sync alone is not claimed as a
  cross-platform durability proof;
- UI, tray, or diagnostic rendering failure after successful activation does not
  roll back the core state transition; and
- an installed but non-admissible pack remains installed and selectable later
  when capacity or route changes.

The exact atomic persistence mechanism must follow the existing local-state
safety contract: private staging, sync as required, no partially visible record,
and startup recovery from an interrupted replacement.

## Layer ownership

### Open core

Open core owns all trusted and fail-closed logic:

- footprint contract and inventory facets;
- resident keys, canonical owner, and scoped owner registry;
- backend quote/admission integration;
- candidate transaction and typed fallback;
- receipt wire types and safe redaction;
- active-selection record schema, atomic persistence primitive, and migration
  reader; and
- conformance gates for every model and auxiliary runtime.

### Server

Server owns host orchestration only:

- activation barrier and session/realtime coordination;
- active runtime slot and non-fallible publication seam;
- activation command and error mapping;
- startup reactivation from the durable selection;
- bounded receipt storage and local diagnostic endpoint; and
- warm-up as a caller of the common candidate transaction.

The request-concurrency semaphore remains distinct from physical-memory
admission. It controls service QoS; the broker controls physical capacity.

### Desktop

Desktop owns product experience only:

- request activation from the daemon;
- wait for an `ActivationReceipt::Committed` result before displaying success;
- display installed-but-currently-unavailable state and the limiting resource;
- expose execution preference using daemon-authoritative provider/device data;
- retain compatibility for existing `auto`, `cpu`, and `accelerated` preferences;
  and
- never implement a parallel TypeScript memory formula or write default-model
  state directly.

The catalog's static RSS field may remain a coarse download/discovery hint. It
must not enable or certify runtime activation.

## Validation matrix

### Weight-free conformance

For every architecture descriptor:

- footprint facet is explicit and has no wildcard/default escape;
- resident component ids and variants are unique;
- provider/placement capabilities match execution inventory;
- owner concurrency is serialized or explicitly bounded;
- construction enters canonical owner and candidate transaction seams;
- bare paths, coarse GPU keys, family-local brokers, and direct cache publication
  fail source/inventory audit.

### Broker and backend simulation

Cover:

- exact reproduction of the incident numbers;
- dry-run leaves the ledger unchanged;
- forecast succeeds, capacity changes before activation, fresh activation
  correctly fails, and no durable selection or active pointer changes;
- final reservation repeats fresh facts and remains authoritative;
- multi-chunk context totals and per-chunk alignment;
- exact, upper-bound, provisional, residual, stale quote, and unavailable stats;
- post-allocation overrun and quarantine;
- file-backed same-mapping reuse and distinct-mapping conservative charge;
- host-import failure followed by copied-buffer fallback;
- same content/same lane reuse;
- same content/different provider, device, placement, or scope miss; and
- explicit bounded actor multiplicity.

### Lifecycle and concurrency

Cover:

- cold materialization and warm reuse;
- startup warm-up followed by offline and streaming requests;
- FireRed LLM split request encoder/adapter, decoder checkout, and unified-GPU
  owners receive distinct planned receipts with no untracked construction;
- FireRed Stream-VAD embedded, host-session, and accelerated actor owners are
  enumerable despite not being an ASR architecture row;
- serve-batch has one serialized physical owner policy, while retained
  batch-width runtimes and active slot/session state are separately priced;
- stateful streaming may replay before its first externally visible semantic
  output/decision and cannot replay or switch lane afterward;
- idle unload and content-id eviction;
- actor panic, cancellation, device loss, poison, and quarantine;
- a failed staged owner is never observable concurrently;
- owner-thread destruction precedes broker refund;
- two service roots share physical admission but not resident owners; and
- multiple daemon processes are visible as external pressure, not merged owner
  receipts.

### Activation failure injection

Inject failure at every stage:

- pack verification;
- candidate resolution;
- quote/stat observation;
- broker reservation;
- native materialization;
- first-compute attestation;
- reconciliation;
- V2 staging write and sync;
- atomic replacement;
- durable commit before in-memory pointer exchange; and
- pre-publication process restart.

Also cover:

- `Installed`, `NotInstalled`, and `Unset` V2 resolution;
- CLI read-only fallback, pull/install no-auto-default, and explicit
  daemon-delegated activation;
- same-directory replacement and crash failpoints immediately before/after the
  Windows replace operation;
- advisory forecast success followed by activation-time pressure rejection; and
- server HTTP, desktop Tauri, and desktop receipt-rendering projections.

Before durable commit, the old durable selection and active runtime must remain
unchanged. After a committed durable record and restart, startup must reverify and
reactivate it rather than claiming stale process memory. Orphan staging files
must be ignored or safely cleaned, and recovery must accept only a complete,
validated old or new record.

### Family and provider matrix

Run all 16 ASR families and persistent auxiliary families over every
inventory-declared provider/placement combination. Unsupported combinations must
be absent from candidate generation, not fail later and silently append CPU.

Real-host release gates must include at least:

- CPU-only host;
- Apple Silicon Metal;
- NVIDIA CUDA;
- AMD HIP/ROCm;
- discrete Vulkan; and
- integrated/UMA Vulkan.

Each real-host gate uses a real development `.oasr` pack and exercises cold,
warm, and pressure conditions. Performance measurements, when required, run in
an otherwise clean exclusive window; correctness builds and tests need not be
serialized merely because they touch backend code.

For the original class of failure, the minimum real-host sequence is:

```text
single daemon with PID receipt
→ activate one verified pack
→ startup/realtime warm-up
→ offline request for the same content and exact lane
→ inspect owner receipts
→ attempt another model activation under controlled pressure
→ verify rollback preserves the old active model
```

## Acceptance criteria

The design is implemented only when all of the following are true:

1. every resident allocation, including request-scoped and non-ASR auxiliary
   owners, can be attributed to one canonical owner-instance receipt;
2. every live family, auxiliary, split/unified pool, and serve-batch retained
   runtime declares bounded ownership topology in the inventory projection;
3. all compiled and enumerated providers enter the same owner and activation
   contracts while preserving host/device partitions, weight-placement rules,
   and native memory semantics;
4. family facets contain no provider bytes, while the ggml/backend adapter alone
   expands physical allocation specifications;
5. production code has no unplanned family-local JIT owner, retry, publication,
   or fallback path outside the prepared topology;
6. model activation is admitted, materialized, attested, reconciled, persisted,
   and published as one recoverable transaction that deepens existing modules;
7. `default_selection` V2 is the only durable authority, preserves
   `Installed | NotInstalled | Unset`, and cannot be bypassed by pull/install or
   CLI fallback;
8. any activation failure or forecast/activation race preserves the previous
   durable selection and active runtime;
9. desktop neither decides physical capacity nor persists model selection;
10. startup warm-up, stateful streaming, offline execution, serve-batch, and
    split/unified routes cannot create unpriced resident multiplicity or replay
    after the semantic-output frontier;
11. owner receipts can confirm or refute the original 11.49-GB hypothesis;
12. deletion/source tests prevent old owner, retry, JIT, rebind, and persistence
    paths from returning; and
13. the real-host CPU, Metal, Vulkan, CUDA, and HIP matrix passes cold, warm,
    pressure, rollback, atomic-recovery, and receipt-attribution gates before
    release.
