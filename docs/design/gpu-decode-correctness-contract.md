# GPU decode correctness contract

Status: fail-closed software contract implemented; release remains blocked on
missing or stale real-hardware and product evidence.

Historical evidence baseline (the source snapshot on which the defect was
first proven, not a claim about the current release candidate):

- OpenASR source: `562f3fa7e498b3cd0e94908b99477351a0aa6ef1`
- vendored openasr-ggml pin: `0db3a287511085fb1564fea3f86839f9e40ca39e`


> Note: This document retains the normative GPU decode correctness contract,
> capability model, conformance gates, receipts, and acceptance criteria.
> Pre-implementation incident forensics, RX 9060 XT checkpoint diaries,
> completed Phases 0-6 migration checklists, and review Q&A are preserved in
> Git history.

## Accepted completion program

The remaining work is an implementation program, not a permanent
`BLOCKED_BY_HARNESS` disposition. The program is complete only after the shared
runtime can produce and the release gate can consume real provider evidence for
the layers below.

### Current diagnostic limitations

The following baseline outputs must not be promoted into stronger claims:

- `generate_backend_hardware_evidence.py` produces artifact-bound FullDevice
  placement/resource evidence for HIP or CUDA. It does not prove token parity,
  graph reuse, ownership lifecycle, or product behavior.
- an ordinary `bench-receipt short-audio --trace-out` run is a request-scoped
  runtime diagnostic, but its receipt currently carries no versioned correctness
  evidence and cannot close the final matrix;
- older short-audio diagnostics derived `graph_rebuilt=true` from the selected
  `FreshGraph` plan. The current emitter instead requires a runtime-minted
  compute/output witness bound to the `created` or `existing_graph_observed`
  origin in effect at that compute; a later observation-scope re-attach on the
  same graph identity does not make earlier origin events ambiguous. Missing
  origin, start, complete, or readback still fails closed. This correction does
  not make an ordinary evidence-less bench receipt release-authorizing; and
- the Desktop JavaScript plugin-switch runner is a machine-protocol smoke. It
  does not start the packaged Tauri application or traverse the production
  kernel-switch transaction and `DaemonSupervisor`.

These limitations are required producer work. They are not waivers.

### Transducer selection traces

X-ASR and Parakeet TDT use scalar CPU heads for ordinary inference. With
`--trace-out`, the CPU reference executes a graph head with the same pack on
the CPU so each selection, including blank, has a native output read. Traced
and ordinary CPU heads have distinct cache identities. A graph trace keeps
rankings only. Add `--logits-out` to retain the complete vocabulary rows.
Both token selectors use the last maximum under Rust's finite `f32::total_cmp`
order (+0 ranks above -0). Neither uses compact first-max selection.

TDT reads duration scores separately from the same joint compute. Its token
trace covers the vocabulary including blank. It cannot establish frame or
timestamp parity. Compare native word boundaries with ordinary CPU inference
separately. A scheduled hybrid TDT graph cannot supply the required direct
readback sequence and rejects strict tracing. Local traces do not authorize
a device or replace signed, target-specific evidence.

### Exact capability cell

Activation evidence is keyed at least by:

```text
release subject
x core / host ABI
x binary / plugin artifact identity
x pack content identity
x family / model / quant
x topology
x provider
x concrete target or explicitly approved target set
x placement / output plan
x capture / scheduler mode
x evidence revision
x Auto / Explicit activation mode
```

Exact target is the default. Cross-target approval requires a separately
reviewed equivalence proof and an `approved_target_set` digest. Provider hardware
schema v2 may project genuinely target-invariant build or packaging properties;
it cannot project family token correctness from one gfx/SM target to another.

Base `FullLogits + FreshGraph` execution, native compact selection, persistent
graph reuse, and graph capture are independent capabilities. Passing one never
authorizes another.

The runtime ownership and activation contract owns the typed approval path from
an `ExecutionCandidate` to an `ApprovedExecutionCandidate`. This contract
requires that the approval bind the exact output/reuse plan and that no family
code parse a provider, catalog, matrix, or approval record.

### Observed graph lifecycle

Formal graph evidence is emitted at the shared ggml runtime events where the
operation actually occurs. It contains bounded, opaque process-local identities
for:

- graph instance and generation;
- an `existing_graph_observed` attachment when a later request starts observing
  a graph prepared by an earlier request in the same process;
- prepare generation;
- compute sequence;
- rebuild event and typed reason;
- input, output, and KV write generations plus the generation actually consumed;
- a readback-layer-minted logical output-row witness containing a bounded row
  index/count. Family code can carry and serialize this witness but cannot
  construct or deserialize it; batched selection rows must exactly partition
  the observed native output byte count;
- native capture support, exact-graph tracking, and enablement observed both
  immediately before and after compute;
- pre-existing capture executable generation and its last native change,
  separately from an instantiate/update/replace caused by the measured
  compute;
- graph poison; and
- graph drop.

Native pointers are never serialized. IDs are never compared across daemon
starts. Formal cold/reuse pairs carry distinct random request IDs plus the same
process-random nonce and OS process ID before any process-local graph identity is
compared. Planner state, `Option<prepared_graph>`, provider labels, caller-
supplied trace headers, and reuse mode cannot synthesize these events.
Serialized lifecycle events use an exact per-kind field contract. Rust artifact
parsers and the Python finalizer reject unknown, missing, reordered, or
unpaired capture fields before consuming the event semantically.

Attachment is scoped to each transactional request/candidate attempt, not only
to collector pointer identity. A warm scope must repeat the live native capture
state and any pre-existing executable generation before its first compute; a
failed attempt may roll back its events but cannot suppress those observations
from the succeeding scope.

The evidence must prove that fresh steps use distinct graph generations, reuse
retains the intended graph/capture executable, refreshed input/output/KV state is
consumed by the correct compute, topology changes rebuild for the declared
reason, and poisoned graphs cannot execute or re-enter a cache. A first
post-compute observation cannot be labeled as creation: the producer must use
the read-only native ABI before and after compute so an executable that already
existed in the backend context is reported as observed, not newly created.

### Required shared producers

One backend-neutral implementation serves HIP, physical Vulkan, and CUDA:

1. An exact-route Layer-1 producer runs the final binary/plugin on the selected
   physical device and covers the complete semantic selector fixture set.
2. A capture-aware Layer-2 producer verifies actual persistent input/output/KV
   refresh, topology rebuild, scheduler/capture identity, poison/drop, and
   fresh/reuse behavior.
3. A production-shape four-quadrant producer runs A/B/C/D in independent runtime
   instances. Unsupported C/D cells remain explicit and non-activatable.
4. A real-family producer fills the existing `ShortAudioReceipt evidence.v1`
   schema with complete artifact/matrix bindings, token traces, required
   logits/scores artifacts, actual graph lifecycle, and cold plus same-process
   warm/reuse evidence.
5. The artifact-bound hardware producer is generalized to physical Vulkan
   without allowing software Vulkan to populate a physical-device cell.

The shared implementation for items 1-3 is executed by the isolated
qualification child after the signed final provider is loaded. Its nested typed
report is revalidated by the parent and is deliberately not consumed by the
capability finalizer. Formal release authorization still requires item 4 to
carry the same observed lifecycle through the existing short-audio receipt and
trace schema; no standalone conformance JSON is a policy authority.

The real-family producer must emit the separate `placement_resource` and
`token_transcript` evidence classes expected by the common gate. A diagnostic
receipt whose evidence field is absent remains non-authorizing.

### Product and release interaction

The Desktop product gate launches the packaged Tauri application and enters
through public IPC, production `kernel_switch_neutral_impl`, the production
`DaemonSupervisor`, real transcription, persistence, and rollback. Direct core
CLI control, handwritten Desktop state, or script-simulated rollback cannot
populate that gate.

Artifact publication and capability activation are separate gates. A final CUDA
artifact may be published inert for qualification, but ordinary Auto, Explicit,
and Desktop execution cannot see it until exact cells close and a separately
authorized signed capability/catalog epoch activates them. The ownership and
activation contract owns qualification, old-client rejection, revocation, and
the publication sequence.

This design complements [GPU weight placement](gpu-weight-placement.md),
[Decoder state and native memory planning](decoder-state-memory-planning.md),
[Runtime source preflight](runtime-source-preflight.md), and the
[Model-family lifecycle](model-family-lifecycle.md). Those documents remain
authoritative for placement, state sizing, immutable runtime sources, and
family inventory. This document owns a narrower question: when a decode path
selects a discrete token or code on a device, what proves that the result is the
same one the family's host oracle would have selected from complete logits or
scores?

## Executive decision

The observed FireRed AED failure is not evidence that inference silently moved
to the Intel integrated GPU. The diagnostic process loaded the CUDA plugin,
enumerated an RTX 4070 Laptop GPU, selected `CUDA0`, and then ran the FireRed
request in that process. The decoder emitted the same token eight times by
greedy step 7, the shared degenerate-loop guard truncated that decode, and the
request was later canceled. Dolphin completed in the same CUDA environment.

Dolphin's success is useful but narrow evidence. Dolphin does not use the
FireRed AED autoregressive device-top1 and reusable-KV path. It proves neither
that the FireRed logits were correct nor that the token selected from those
logits was correct.

The investigation found a separate, source-proven shared defect. OpenASR's
`top1_argmax_first_max_reversed` helper assumes that ordinary ggml `ARGMAX`
selects the last column when multiple values share the maximum. That assumption
holds for the current serial CPU and Metal implementations, but CUDA, Vulkan,
and the HIP-derived path use parallel reductions with no portable stable-last
contract. Reversing the vocabulary row and applying ordinary `ARGMAX` therefore
cannot implement OpenASR's deterministic first-maximum contract on those
backends.

This defect blocks capability activation even though exact maximum ties may be
uncommon; it also blocks a release if any already-selectable lane still uses the
defective path. It affects a shared production path used directly or indirectly
by multiple families. It must be fixed centrally. It is not, by itself, enough to attribute
the entire field failure: a constant token sequence can also result from stale
persistent output, reusable-KV state, mask or row-update defects, or incorrect
encoder/cross-attention values. The implementation must first run the
experiments in this document and preserve that epistemic boundary.

The target solution is:

1. keep complete logits/scores plus the family host oracle as the correctness
   baseline on every execution lane lacking proven compact-selection capability;
2. replace first-max reverse-gather emulation with native `ARGMAX_FIRST` on
   execution lanes that support and have validated it;
3. bring other device-side selectors, including XASR and MiMo RVQ, under the same
   declared host-oracle contract without changing their tie semantics;
4. separate device selection, persistent graph input/output refresh, and
   reusable-KV correctness into planner-internal runtime evidence;
5. validate backend operators, reusable graphs, and real model packs as three
   distinct layers; and
6. make the resulting evidence an exact-backend capability-activation gate,
   rather than post-release monitoring; public bytes may precede it only while
   they remain `PublishedInert` and unselectable.

No family-specific FireRed workaround satisfies this contract.

## Target capability model

The target is a shared runtime capability contract. Family code declares model
semantics and consumes a resolved output plan. It does not parse provider names
or maintain a family-specific provider table.

### Independent capabilities

At minimum, the selected execution lane must expose typed statements equivalent
to:

- `NativeArgmaxFirstCapability`
  - native operator support;
  - supported input/output type and shape;
  - deterministic first-tie semantics;
  - validated output materialization and readback.
- `PersistentInputRefreshCapability`
  - token, row, position, mask, and other mutable inputs are observed on every
    graph execution.
- `PersistentOutputRefreshCapability`
  - scalar token and full-logits outputs reflect the current execution rather
    than retained storage.
- `ReusableKvGraphCapability`
  - in-place KV updates, causal masking, and subsequent reads are correct for the
    selected lane.
- `SchedulerCompatibility`
  - whether the graph can run under the multi-backend scheduler without losing
    refreshed inputs or violating placement.
- `CaptureCompatibility`
  - whether native executable-graph capture is disabled, unsupported, or proven
    for this graph contract.

These are planner-internal evidence dimensions and receipt fields, not six new
family-facing capability types. OpenASR already has the correct integration seam:
`GgmlBackendCapabilities` resolves backend facts once, and
`ResolvedFamilyRuntimeInput` carries the typed `GgmlNativeGqaCapability` into
family execution without requiring families to parse names such as `HIP0`.
Device selection must follow that pattern rather than create another registry or
expose a shallow capability-combination API to every family.

There is exactly one shared output-plan combiner:

```text
family tie/decode policy
+ request logits consumers
+ selected lane evidence
= FullLogits | NativeFirstMaxToken
```

A future family with a different host oracle, such as XASR last-max selection,
may resolve to another explicitly named native plan only after that tie policy
has a typed and proven lane capability. Family code sees the immutable resolved
plan and reuse mode; it does not independently combine the evidence dimensions.

`device_greedy_step_output_mode` currently matches
`ExecutionProvider::Cuda | Vulkan` directly. That provider allowlist must be
removed. Provider parsing and concrete `supports_op` probes belong at the shared
runtime boundary, consistent with the existing native-GQA design and the
repository's family/runtime boundary.

### Sources of capability

A capability is valid only when all of these agree:

1. the actual selected backend device reports support for the concrete ggml
   operation and shape;
2. the OpenASR runtime path satisfies placement, scheduler, and memory ownership
   constraints;
3. backend-level conformance has passed for the compiled plugin and target; and
4. reusable-graph and real-family evidence has passed where those stronger
   capabilities are requested.

`ggml_backend_dev_supports_op` is an appropriate no-allocation source for native
operator support. It is not, alone, evidence for persistent graph or real-model
correctness.

### Pack policy and lane capability

The pack and architecture determine:

- logits width and representation;
- decode policy;
- suppression, phrase-bias, timestamp, or probability consumers;
- state topology; and
- whether a compact token hint is semantically legal.

The physical execution lane determines:

- native operator support;
- provider/device identity;
- persistent graph capability;
- scheduler and capture behavior; and
- validated backend evidence.

The one shared planner combines those inputs before runtime-owner acquisition;
family code receives only the immutable output plan and reuse mode described
above.

Where graph topology or retained tensors differ, the output plan is part of the
runtime-owner/cache key. Current coverage is mixed:

- FireRed AED, Moonshine decoder, Granite, and Cohere unified-runtime keys
  already include output mode;
- Qwen and the FireRed LLM, FunASR Nano, MiMo, and MOSS wrappers keep the fused
  head resident and intentionally allow one owner to serve hint and non-hint
  requests; that remains legal only while one retained graph topology genuinely
  supports both plans;
- Cohere's split decoder is currently fixed to full logits; and
- SenseVoice can build full-logits or frame-token-id graphs while its cache key
  currently contains only pack and execution lane.

Migration must preserve deliberate topology unification rather than adding mode
to every key mechanically. If native `ARGMAX_FIRST` changes retained tensors,
output roots, allocation, or reusable graph topology, the resolved plan enters
the key. SenseVoice requires explicit correction or proof of one topology before
compact mode remains enabled. Native argmax capability is execution-lane
identity, not pack identity, and is never persisted as a model property.

### Correctness baseline

`FullLogits` (or complete scores for a non-token selector) means the model still
runs on the selected CUDA, Vulkan, HIP, or Metal FullDevice lane. Only the
selection row is read back for the family host oracle. It is not a CPU inference
fallback and does not weaken placement guarantees.

Any lane/tie-policy pair without complete compact-selection evidence uses the
complete-output plan. Unknown is not interpreted as supported.

### Native first-max path

For proven first-max lanes:

- CPU, CUDA, Vulkan, and HIP use native `GGML_OP_ARGMAX_FIRST`;
- Metal uses `FullLogits` until a native Metal implementation and all three
  conformance layers pass;
- family code requests a semantic first-max output rather than constructing a
  reverse gather; and
- the runtime validates that no request feature needs complete logits.

A last-max or other family oracle is a different output-plan request. It does
not reuse `NativeFirstMaxToken` and does not reinterpret ordinary parallel
`ARGMAX` as deterministic. XASR therefore retains host last-max selection until
a corresponding native lane capability is explicitly implemented and proven.
MiMo RVQ likewise retains host first-max code selection unless its compact
selector passes the same semantic contract.

After all consumers migrate, delete:

- reverse-index static tensors;
- reverse-index uploads;
- `GET_ROWS` vocabulary reversal;
- transpose/cont operations used only for reversal;
- reversed-token remapping helpers;
- reverse-index memory quotes; and
- source tests that preserve the obsolete path.

## Three-layer conformance gate

No single layer substitutes for another.

### Layer 1: backend operator

On every actual backend claiming native first-max support, test:

- unique maximum;
- exact tie with first-max oracle;
- all values equal;
- negative values;
- the defined non-finite-value policy;
- single and multiple rows;
- the real FireRed vocabulary width;
- changing inputs across repeated execution; and
- fail-closed rejection of unsupported type, layout, or shape.

The non-finite policy is exact: if any element of an `ARGMAX_FIRST` row is NaN,
positive infinity, or negative infinity, the operator returns signed `-1`.
The family/runtime token boundary must reject that sentinel. It must never wrap
or clamp it into a vocabulary token, and no backend may substitute a different
NaN reduction order.

Run the tests on real hardware and the final compiled plugin. A software Vulkan
implementation is useful additional coverage but not proof for a physical
Vulkan device.

### Layer 2: reusable graph

For each enabled provider and graph shape:

- assert that reuse is actually active, not silently rebuilt;
- compare fresh and reusable full logits at every step;
- compare the device selector with the family-declared host oracle from the same
  logits/scores;
- execute repeatedly with changing token, row, position, and mask inputs;
- prove scalar and full-logits outputs refresh;
- validate in-place KV writes and subsequent reads;
- change cross-frame or logical topology and require rebuild; and
- validate the explicit scheduler and capture policy.

### Layer 3: real model family

Use:

- the release candidate binary and plugin;
- the staging signed catalog;
- a verified real `.oasr` pack;
- an isolated, newly created `OPENASR_HOME`;
- a fixed and hashed public short-audio fixture; and
- a CPU full-logits oracle generated by the same source revision.

For cold and same-process reuse runs, require:

- exact provider/device and FullDevice placement;
- no silent candidate or CPU fallback;
- per-step token trace parity;
- stop reason parity;
- degenerate-loop result parity;
- final transcript parity;
- output-plan and reuse-mode evidence; and
- bounded, artifact-bound receipts.

Close every advertised family/provider combination. Unsupported or untested means
not activatable for that family on that provider. It does not mean "shared ggml
path, expected to work."

A synthetic operator test remains necessary but insufficient. The prior Qwen HIP
incident demonstrates why only a real model exercises the complete operator and
shape composition.

## Release and audit contract

### Current gaps

The GPU optimization commit `d8fb8af8c` changed 113 files, added roughly 20,000
lines, and touched 15 model modules. The available release gates did not require
a real-pack correctness matrix for those affected families and providers.

Current evidence has different scopes:

- family regression pulls real packs and compares transcripts, but its execution
  is CPU-only;
- several model audit forms explicitly mark CUDA, Vulkan, or HIP as untested or
  deferred;
- historical form checks did not replay measurements. Current
  [qualification](../model-audits/README.md) checks lane results and artifact identity;
- the Qwen GPU parity workflow is a manual raw diagnostic, not a release gate,
  and has no completed passing historical run at this evidence baseline;
- backend hardware evidence can prove artifact identity, fresh-process
  determinism, FullDevice placement, and no CPU fallback for its selected
  workload, but not every family or token path;
- Vulkan lavapipe smoke is software and synthetic; and
- scheduled and release-event family regression runs are post-publication
  monitoring; the reusable pre-publication CPU contract now blocks the release,
  while GPU correctness remains an exact-target activation gate.

These facts explain how CPU correctness, plugin packaging, and placement could
all appear healthy while FireRed CUDA token correctness remained unproved.

### Three gate classes

Keep these result classes separate:

| Gate | Proves | Does not prove |
|---|---|---|
| Build and packaging | build, ABI, signature, hashes, archive contents | runtime placement or model correctness |
| Placement and resource smoke | selected device, FullDevice compute, no fallback, resource observations | token or transcript correctness |
| Token and transcript correctness | real model behavior against the oracle | packaging completeness unless artifact-bound |

An `Activated` provider requires all applicable classes. The core release may
publish signed provider bytes as `PublishedInert` after build/packaging and the
CPU family gate; inert bytes are not runtime-selectable.

### Required release and capability-activation DAG

```text
build immutable release candidates
-> sign and attest candidates
-> generate and sign a staging catalog with every provider PublishedInert
-> run the release-candidate CPU family and packaging/CDN gates
-> obtain human release approval
-> deploy the PublishedInert catalog and publish those exact release bytes
-> run real-hardware backend evidence on the exact public bytes
-> run reusable-graph, family token-parity, and Desktop plugin-switch matrices
-> validate and bind both evidence classes to exact target and backend id
-> obtain separate human backend-scoped activation approval
-> sign and deploy a new Activated catalog epoch
-> run monitoring and retain one-way revocation
```

Publishing immutable `PublishedInert` artifacts is not capability activation.
The neutral runtime rejects those providers in Auto and explicit selection, so
post-publication hardware testing can bind the exact distributed bytes without
making an unproved lane usable. Do not activate first and treat release-event
regression as the blocker: qualification and explicit activation are separate
fail-closed transitions. Scheduled and release-event family jobs remain
monitoring and do not grant GPU authority.

### Generated evidence matrix

Generate the required matrix from the architecture inventory, public model
catalog, and backend catalog rather than maintaining an unrelated handwritten
family list. At minimum, include:

```text
public family and runtime topology
x advertised provider/placement
x representative shipped weight types needed to cover distinct kernels
x cold and same-process reuse
```

A provider can be built without being advertised for a family. Missing real
correctness evidence narrows activation support; it does not silently waive the
gate.

### Audit semantics

For any family/provider lane advertised as Auto-eligible or explicitly
selectable:

- `Untested`, `Deferred`, missing, or stale evidence blocks activation;
- a CPU result cannot populate a GPU cell;
- a placement receipt cannot populate a token-correctness cell;
- an audit form cannot grandfather a production execution path with no evidence;
- evidence includes artifact, pack, fixture, provider/device, driver, execution
  plan, and result identity; and
- the backend activation transition consumes both hardware and matrix receipts
  before a provider becomes publicly selectable;
- execution policy generates only family/provider placements whose correctness
  cell is approved; and
- memory pressure may choose among approved placements of the same model but
  cannot turn an unproved GPU failure into silent CPU execution.

### Desktop plugin-switch E2E

The product gate must exercise:

1. download the real release candidate plugin and vendor runtime;
2. verify signature, hashes, ABI, and target compatibility;
3. install with atomic selection state;
4. restart the daemon;
5. verify the actual provider and physical device;
6. transcribe a real verified pack;
7. restart the application and daemon again and prove selection persists; and
8. inject failures and prove the previous working backend is preserved.

A UI "ready" state cannot precede backend verification and the required product
smoke.

## Execution receipts

Every request using a compact device token or a reusable graph should expose a
bounded local receipt containing:

- requested execution intent;
- selected provider, stable device identity, and placement;
- resolved output plan, including complete logits/scores or the semantic native
  compact selector and declared family oracle;
- the capability evidence revision used to derive that plan;
- scheduler and capture modes;
- fresh or reusable graph mode;
- graph rebuild reason when topology changes;
- typed candidate failures and fallback chain; and
- token-trace or logits-trace artifact identity when running a conformance gate.

Production receipts must remain privacy-safe and bounded. They must not include
raw audio, model weights, secrets, or unnecessary local paths. Runtime policy
uses typed facts, never parsed receipt text.

Extend the existing [short-audio receipt](short-audio-receipt.md) schema and
artifact-binding path for these correctness records. Do not create a third JSON
receipt format or another policy authority. The extension must preserve the
existing receipt's versioning, deterministic identity, redaction, and validation
boundary while adding output-plan, token-trace, reuse, and lane evidence.

## Interaction with runtime ownership and model activation

GPU output correctness and runtime ownership are related but separate contracts.
They should not land as one unreviewable change. Local-dev Vulkan
`funasr-nano:q4_k` now has both: token evidence.v1 (this contract) and a
verifier-passing diagnostic ColdWarm ownership envelope (the ownership
contract). Compact output remains disabled.

The required sequencing is:

1. determine the first divergence with the evidence probes;
2. define shared lane capabilities and output-plan derivation;
3. replace the selector and migrate all consumers;
4. validate and enable provider/family cells; and
5. then implement the broader runtime ownership and atomic model-activation
   design against this corrected execution contract.

The ownership design may continue through review while this work proceeds, but
its implementation must not freeze the old assumption that a generic GPU-class
lane implies reusable-KV and compact-output correctness.

The implementation deepens the existing `GgmlBackendCapabilities` and
`ResolvedFamilyRuntimeInput` seam, following `GgmlNativeGqaCapability`. It must
not create a parallel capability registry, a second family-to-provider table, or
six family-facing evidence types. The shared planner resolves lane evidence,
family tie/decode policy, and request logits consumers exactly once.

The integration seam is:

```text
verified pack and family policy
+ exact execution lane and typed capabilities
-> immutable output plan
-> canonical runtime owner acquisition/materialization
-> graph execution and request receipt
```

The native first-max capability belongs to the physical execution lane, not the
pack. The pack determines output shape and whether its decode policy may consume
a token hint. The resulting output mode belongs in an owner/cache key whenever
it changes graph topology or retained tensors.

Activation failure must preserve the previous durable selection and active
runtime. This document does not redefine that transaction; it requires the
activation transaction to stage and attest the selected output plan before
publication.

## Validation matrix

### Short-audio correctness

For each affected topology and declared tie policy:

- CPU fresh complete logits/scores and the family host oracle;
- selected GPU fresh complete logits/scores;
- selected GPU reusable complete logits/scores where reuse applies;
- selected GPU fresh native compact selection;
- selected GPU reusable native compact selection where reuse applies;
- cold process and warm same-process rerun; and
- fp16 first, then q8_0 and q4_k where applicable.

Compare each device-selected token or code with its family host oracle before
evaluating final text. Record top-2 margins so a near-tie can be separated from
a gross logits divergence.

### Platform coverage

| Platform/provider | Required status before compact device selection |
|---|---|
| x86/ARM CPU | native operator and family host-oracle parity |
| Apple Metal | target state is complete logits until a semantic native selector and all gates pass; migrate the current Qwen-shaped reverse exception |
| NVIDIA CUDA | semantic operator, persistent graph, real-pack family parity; capture is currently compiled out and therefore projects as `unsupported`, not runtime `disabled` |
| physical Vulkan | semantic operator, persistent graph, real-pack family parity |
| AMD HIP/ROCm | semantic operator, current capture-on persistent graph, Qwen-shaped and other advertised family parity |

A single representative device may approve a target matrix only for behavior
that is genuinely target-invariant and cryptographically bound to all approved
artifacts. Family correctness cannot be projected from XASR to FireRed or from
one decoder topology to another.

### Negative coverage

Tests must fail closed when:

- the native operation for the requested family tie policy is absent;
- the selected output shape or type is unsupported;
- the request needs full logits;
- scheduler or the current capture mode lacks evidence;
- persistent inputs or outputs do not refresh;
- graph topology changes without rebuild;
- provider/device identity changes under a cached owner;
- a candidate falls back without a typed policy authorization; or
- required release evidence is missing, stale, or bound to another artifact.

## Acceptance criteria

The work is complete only when all of the following are true:

1. The field failure has a demonstrated first divergent stage on a representative
   short Windows CUDA fixture.
2. The confirmed first-max tie defect is fixed independently of the field
   attribution.
3. All production reverse-selector calls, tensors, remapping, and memory quotes
   are removed.
4. Every compact device-selected token or code matches its declared family host
   oracle under a typed lane capability; first-max consumers use native
   `ARGMAX_FIRST`.
5. Every lane lacking the required semantic capability uses complete
   logits/scores without changing the selected model backend or placement.
6. Device selection never bypasses a request feature that consumes logits or
   silently changes XASR/MiMo/SenseVoice tie or output semantics.
7. Fresh and reusable per-step logits and tokens agree on every enabled lane.
8. Persistent inputs, outputs, KV state, and topology rebuild behavior have
   explicit conformance evidence.
9. Every affected public family has real-pack correctness evidence for every
   advertised provider and required weight-kernel class.
10. CPU, Metal, CUDA, physical Vulkan, and HIP support are represented by actual
    evidence or by explicit non-activation.
11. Backend-op, placement, and token-correctness evidence remain distinct and are
    bound to release artifacts.
12. Family and provider correctness is a capability-activation blocker;
    publishing inert artifact bytes cannot make the provider selectable.
13. Desktop plugin switching passes install, restart, real-transcribe,
    persistence, and rollback E2E.
14. Request receipts identify provider/device, placement, output plan, reuse mode,
    and typed fallback without exposing sensitive data.
15. Runtime ownership and model activation consume the corrected output-plan
    contract and preserve the previous active runtime on failed activation.
16. No family-specific provider table, silent CPU fallback, alternate greedy
    loop, or evidence-free compatibility escape remains.
