# `.oasr` Package Contract v1 (GGUF)

Status: normative contract for the ggml-only migration track.

## Scope

- `.oasr` is the OpenASR distribution extension.
- v1 payload is **standard GGUF bytes**; OpenASR does not define a custom outer container for v1.

## Two distinct boundaries

OpenASR deliberately separates a low-level *container probe* from the
user-facing *extension contract*; they are not the same check.

### Low-level container magic probe (extension-agnostic)

`ggml_runtime::package_probe::probe_ggml_package_path` and
`validate_ggml_runtime_source_path` identify a package by its first four magic
bytes, never by extension:

1. `GGUF` magic is accepted (the `.oasr` v1 payload is standard GGUF bytes).
2. `OASR` magic is a reserved probe result. Runtime validation rejects it.
3. Any other/unknown magic fails closed.

This reader is intentionally extension-agnostic so internal GGUF test fixtures
remain loadable regardless of filename.

### User-facing `.oasr` extension contract

Public producers and consumers gate on the filename extension via
`has_openasr_runtime_pack_extension` (`OPENASR_RUNTIME_PACK_EXTENSION = "oasr"`):

1. `.oasr` is the sole supported user-facing runtime-pack extension.
2. The CLI run input (`--model-pack`) and the `import-*-local` converter output
   accept/produce only `.oasr`. The legacy `.gguf` extension is no longer
   accepted at any public boundary.

## OpenASR Metadata Keys (GGUF KV)

The shared writer in `crates/openasr-core/src/models/oasr_metadata.rs`
sets `openasr.package.version` to the string `"1"` and writes
`general.architecture` for both routes.

ASR envelopes also carry `openasr.model.family`, `openasr.model.architecture`,
`openasr.audio.frontend`, `openasr.decode.policy` and the tokenizer identity
from the architecture descriptor. Auxiliary envelopes omit ASR-only fields.
The current writer does not require an `openasr.runtime.min_version` key.
Check catalog compatibility independently of the package envelope.

Optional feature metadata:

- `openasr.features.diarization = "cohere-token-stream-v1"` declares that a
  Cohere runtime pack can expose speaker diarization when the tokenizer also
  carries the required diarization/timestamp speaker tokens. OpenASR still
  fails closed for other families or incomplete tokenizers.
There is no pack-level realtime/streaming feature key. Realtime capability is
derived entirely from the built-in streaming-executor registry (the pack's
family must have a registered streaming executor); a pack cannot self-declare
streaming and metadata alone can never turn offline execution into streaming.

## Runtime selection

Backend and runtime execution are selected from the typed metadata keys above
(family/architecture/frontend/decode-policy/feature flags), never by parsing
free-form strings. Package format tier names (`fp16`, `q8_0`, `q4_k`, ...)
describe portable payload facts only and do not name hardware-specific kernels;
backend/kernel identifiers stay inside the ggml runtime layer that consumes this
metadata.

## Forward Compatibility Boundary

- If OpenASR introduces a true container later, it must use distinct `OASR`
  magic and a new format revision document.
- v1 readers must fail closed on unknown/unsupported magic or malformed
  required metadata.
- Runtime-source validation rejecting the reserved `OASR` magic is a
  fail-closed guardrail; it does not imply support for a non-GGUF `.oasr`
  runtime format.
