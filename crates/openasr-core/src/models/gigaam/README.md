# GigaAM-v4

GigaAM-v4 is a local-first, MIT-licensed bilingual Russian/English ASR family
from ai-sage/Salute Developers. Both official checkpoints share the Zapformer
encoder topology and differ by decoder head: RNN-T (`gigaam-v4-rnnt`) and CTC
(`gigaam-v4-ctc`). Each checkpoint exposes a raw token head and a formatted
end-to-end head through the same verified pack.

## Runtime

- Frontend: 16 kHz mono PCM -> HTK log-mel, 64 mel bins, `n_fft = 320`, hop 160,
  no centering; PC and streaming caches share the audited Rust frontend.
- Encoder: 3 Zapformer stacks (4/11/4 layers, widths 768/1024/768), SiLU
  feed-forward blocks, bidirectional tied stack projections, local chunked
  attention with stored RoPE tables and depthwise convolution caches for the
  outer stacks. Offline execution uses full-context F32 attention; native
  streaming runs the same graph in 160/320/640 ms future-context modes with
  per-layer convolution/attention history and explicit flush.
- Decode: greedy CTC collapse and the RNN-T predictor/joiner loop with a
  10-symbol per-frame limit. Word timestamps come from native frame emissions.
  Streaming publication is frame-sync append-only and revision-free.
- Ownership: one admitted pinned-runtime actor per verified pack/lane owns the
  static encoder/head arenas and graph runner; cancellation, memory broker
  leases and idle eviction follow the shared runtime contracts.

## Packs and import

```sh
openasr model-pack import gigaam \
  --package-id gigaam-v4-rnnt --quantization fp16|q8-0|q4-k \
  /path/to/official-checkpoint /path/to/output.oasr
```

The importer accepts only the pinned official GigaAM-v4 CTC and RNN-T
revision contracts (config, safetensors names/dtypes/shapes and both tokenizers
for RNN-T) and writes through `PackEnvelope`/`OasrPackWriter`/`PackVerifier`.
FP16 packs keep the checkpoint weights byte-for-byte. Quantized packs use the
shared native block writer: attention/convolution/embedding matrices keep the
Q8_0 floor, feed-forward matrices use Q8_0 or Q4_K according to the tier, and
tied stack projections stay F16 because the graph uses the stored matrix and
its exact transpose.

Deterministic quantized imports apply the hidden-unit pairing from
`ffn_permutation.rs` before block quantization: each feed-forward block's
hidden units are ordered by the original F16 `out_proj` column squared norm
(F64 accumulation, stable index tie-break) so `in_proj` rows/bias and
`out_proj` columns stay mathematically equivalent while block scales group
similar magnitudes. FP16 packs do not apply the transform.

## Validation

- `cargo test -p openasr-core --lib models::gigaam` covers frontend parity,
  graph/list-projection shapes, dual-head decode, streaming state, package and
  runtime contract validation, memory admission and quantized FFN pairing.
- Real-weight tests are ignored unless `GIGAAM_PACK`, `GIGAAM_DATA` and the
  checkpoint environment are supplied. Quality capture uses
  `quality_test::gigaam_quality` with isolated `OPENASR_HOME`; it records both
  heads, offline/batch/stream modes and backend receipts.
- Release scope and measured platform/quality records live in the model
  qualification and task evidence, not in this README.
