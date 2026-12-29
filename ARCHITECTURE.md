# Architecture

A code map for contributors who want to understand OpenASR in about 30 minutes.
It sketches the crates, the transcription pipeline, and the file-layout
convention every model family follows. For the load-bearing invariants a change
must not regress, read [AGENTS.md](AGENTS.md); for contributor setup, read
[CONTRIBUTING.md](CONTRIBUTING.md).

## Crates

OpenASR is a Rust workspace of eight crates centered on the engine crate,
`openasr-core`, which links a vendored [ggml](https://github.com/ggml-org/ggml)
fork compiled from source.

```text
                       openasr-cli            (the `openasr` binary)
                      /     |      \
                     v      v       v
      openasr-system-audio  |   openasr-server (local OpenAI-compatible HTTP API,
       (mic / loopback)     |    |             pairing + remote compute)
                            v    v
                        openasr-core  <---- openasr-client  (TOFU pinning, pairing)
                     (engine: families, <--- openasr-ffi    (C ABI / XCFramework)
                      ggml runtime, .oasr
                      packs, catalog,       openasr-plugin-build (GPU plugin builds)
                      trust boundaries)     xtask                (family codegen/gates)
                            |
                            v
        crates/openasr-core/third_party/openasr-ggml   (ggml fork; C/C++/Metal,
                                                         built via build.rs + CMake)
```

- **`openasr-core`** -- the engine. Model families, the ggml runtime, `.oasr`
  pack parsing, the signed catalog, and every trust-boundary decision (audio
  flow, signature verification, fail-closed dispatch, local-path validation,
  zip parsing) live here. It depends on no other workspace crate.
- **`openasr-cli`** -- the `openasr` binary. Wires the engine to the terminal
  and, for `serve`, to `openasr-server`.
- **`openasr-server`** -- the local HTTP API plus pairing and remote-compute
  serving. Transcription serves only an explicit local pack and never triggers
  a download; the only server-side install path is the operator-authenticated
  pull API.
- **`openasr-client`** -- reusable client-side trust primitives (fingerprint
  pinning, pairing safety codes) for callers that talk to a remote server.
- **`openasr-system-audio`** -- platform system-audio / loopback capture
  backends (macOS / Windows / Linux).
- **`openasr-ffi`** -- C ABI surface and `OpenASR.xcframework` static library
  for iOS/macOS native consumers (see [docs/SDK_IOS_MACOS.md](docs/SDK_IOS_MACOS.md)).
- **`openasr-plugin-build`** -- build/packaging harness for optional GPU backend
  plugin packs (CUDA, Vulkan, ROCm/HIP; see [docs/GPU_PLUGIN_BUILD.md](docs/GPU_PLUGIN_BUILD.md)).
- **`xtask`** -- workspace automation for model-family scaffolding, generated
  projections, and conformance gates (`cargo xtask family new` / `conformance`).

## Transcription pipeline

Every family runs the same shape:

```text
audio bytes -> frontend -> ggml graph -> decode -> transcript
```

1. **Audio.** Input is decoded to 16 kHz mono PCM.
2. **Frontend.** A family-specific feature extractor (e.g. log-mel or fbank)
   turns PCM into the encoder input tensor. See each family's `frontend.rs`.
3. **ggml graph.** Weights are `mmap`ed zero-copy from the `.oasr` pack and bound
   into an encoder (and, for seq2seq, a decoder) compute graph. Graph buffers are
   reused to bound peak RSS.
4. **Decode.** Greedy seq2seq, CTC, or RNN-T decoding produces tokens; the
   tokenizer detokenizes them.
5. **Transcript.** Tokens become the transcript, with optional word timestamps,
   diarization labels, and the requested output format (`text`/`json`/`srt`/...).

For Qwen3-ASR 0.6B and eligible FP16 and Q8_0 packs of FunASR Nano,
Parakeet TDT 0.6B v3 and FireRed AED L-v2, offline CPU sessions without
adapters share a model across requests.
`LoadedModel` keeps the admitted mapping and immutable prepared state in the
content cache. `SessionPool` leases a pinned owner for the encoder, optional
audio adapter, decoder and logits, with a process CPU budget shared across
models and session keys. KV and scratch belong to the session, not
the model. A failed session is retired synchronously; the next lease can bind
the same model. Parakeet uses two concurrent leases per pack, with the encoder,
predictor and joint on the same owner. Its Q4_K artifact has the same tensor
storage types as Q8_0, so the opt-in uses verified content identities, not
filenames or tensor types. FireRed AED also gates on verified pack identity.
It leases one owner across encoder and decoder stages, keeps CMVN and
tokenization request-local, and leaves serve batching on its existing path.
Streaming, selection traces and accelerated execution
retain their prior paths. See [graph cancellation](docs/design/graph-cancellation.md).

CPU graph reuse is a separate decision from model sharing and compact token
selection. On Linux x86-64 GNU with OpenMP, offline Moonshine Tiny (unquantized
or Q8_0) reuses one graph for incremental steps within a request. The graph
updates resident KV rows and
masks the unwritten tail. It does not reuse a previous request's token history.
Other families, adapters, serve batching, streaming and
explicit scheduler or thread environment overrides keep their existing plans.
An API thread budget is not an environment override.

For local file Voice ID, the architecture descriptor selects exactly one source
of recording-local speaker turns:

```text
MOSS decode speaker tokens --------------------------+
                                                      v
other ASR -> FireRed VAD -> segmenter -> ReDimNet -> clustering
                                                      |
                                                      v
                       shared label normalization -> identity evidence/match
                                                      |
                                                      v
                                           transcript attribution
```

MOSS is the only built-in family whose speaker segmentation is `InDecoder`;
every other family declares `External` and reuses the shared pipeline. ReDimNet
is still required on both routes because native speaker turns answer "who spoke
when", while the shared identity stage answers whether that voice matches an
enrolled person. segmentation-3.0 is the permissive default segmenter. Optional segmenters
(DiariZen Large-s80-md-v2 under explicit CC BY-NC 4.0 consent, and Nemotron 3
Diarization) sit behind the same local-activity interface; see
[docs/DIARIZATION_PACK_PUBLISHING.md](docs/DIARIZATION_PACK_PUBLISHING.md).

The whole path is **fail-closed by stage**: each step (pack path, metadata,
tensor index, encoder binding, encoder graph, tokenizer, decoder binding,
decoder graph, decode, text) returns a typed error rather than fabricating
output, and never reaches for the network.

The performance harness drives this exact call path (`transcribe_with_backend`
-> `NativeBackend`), not a re-implementation; see [perf/PERFORMANCE.md](perf/PERFORMANCE.md).

## Model-family layout (`arch/` + `models/`)

Adding or reading a family means understanding two directories under
`crates/openasr-core/src/`:

- **`arch/`** -- the data-driven **architecture registry**. Descriptors declare
  each family's block stack, hyperparameter schema, and component ids
  (frontend / tokenizer / decode policy / executor), routing both composed and
  dedicated-executor families uniformly. This is the "what does this pack need"
  layer and stays model-agnostic.
- **`models/`** -- the executors and shared building blocks. Reusable neural
  blocks live in the sibling top-level `nn/` module (attention, conv, ffn,
  norm, encoder, decoder). Each ASR family has its own subdirectory under
  `crates/openasr-core/src/models/` (`cohere`, `cohere_v2`, `dolphin`,
  `fastconformer`, `firered_aed`, `firered_llm`, `firered_punc`, `funasr_nano`,
  `granite_speech`, `mimo_asr`, `moonshine`, `moss_transcribe_diarize`,
  `nemotron_streaming`, `parakeet_ctc`, `parakeet_tdt`, `pyannote`, `qwen`,
  `sensevoice`, `wav2vec2_ctc`, `whisper`, `xasr_zipformer`, plus diarization
  embedders/segmenters under `diarize/{embed,segment}/`) that assembles those
  blocks into a graph and owns family-specific tensor binding, frontend,
  decode, and local-source import.

A typical family subdirectory (e.g. `models/whisper/`) contains `frontend.rs`,
`ggml_encoder_graph.rs` / `ggml_decoder_graph.rs`, `*_weights.rs` /
`tensor_binding.rs`, `tokenizer.rs`, `greedy_decode.rs`, `package_import.rs`,
and a `runtime_contract.rs`. New families onboard by adding an `arch/` descriptor
plus a thin `models/<family>/` executor over the shared `nn/` blocks -- see
[docs/MODEL_ONBOARDING.md](docs/MODEL_ONBOARDING.md). The rule of thumb from
[AGENTS.md](AGENTS.md): **generic capability sinks into the base layers;
family-specific tensor logic stays under `models/` and `arch/`.**

## Where to look next

| You want to understand... | Start at |
| --- | --- |
| The rules a change must not break | [AGENTS.md](AGENTS.md) |
| How to build and run from source | [CONTRIBUTING.md](CONTRIBUTING.md), [docs/QUICKSTART.md](docs/QUICKSTART.md) |
| Adding a new model architecture | [docs/MODEL_ONBOARDING.md](docs/MODEL_ONBOARDING.md) |
| The `.oasr` pack format | [docs/format/OASR_PACKAGE_CONTRACT_V1.md](docs/format/OASR_PACKAGE_CONTRACT_V1.md) |
| Catalog, registry, and pull mechanics | [docs/MODEL_CATALOG_ARCHITECTURE.md](docs/MODEL_CATALOG_ARCHITECTURE.md) |
| The performance harness and gates | [perf/PERFORMANCE.md](perf/PERFORMANCE.md) |
| What runs today vs. what is deferred | [docs/ROADMAP.md](docs/ROADMAP.md) |
