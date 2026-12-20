# Nemotron 3.5 ASR Streaming

The native runtime accepts a locally converted NVIDIA 0.6B checkpoint.
It consumes mono 16 kHz samples through the shared file and streaming APIs.
The initial window needs 4040 samples. Further windows advance by 5120
samples (320 ms). Lookahead is three encoder frames. This is the model
cadence, not a promise about first-word latency.

Each session owns the pre-emphasis/STFT overlap, three subsampling rows,
56 left-context keys and values per block, eight causal convolution frames,
and two prediction LSTM states. Only model weights, the acoustic frontend
and precomputed relative positions are reusable across sessions. Finish
drains once. Reset also clears pending text and recurrent history.

The importer validates config.json, processor_config.json, tokenizer.json
and model.safetensors. The supported weight recipes are fp16, q8_0 and
q4_k. Convolution kernels and normalization vectors stay in full precision.
The recognizer uses automatic language conditioning by default. An explicit
language must resolve to a supported prompt. Word timing comes from label
emissions on the 80 ms grid. Phrase bias is unsupported.

For local qualification, provide NEMOTRON_SOURCE (checkpoint directory),
NEMOTRON_QUANT and NEMOTRON_PACK (new .oasr path) to the ignored real_import
test. Run real_stream with that pack and NEMOTRON_PCM (mono 16 kHz f32le
speech). The latter verifies identical labels and emission frames after
reset and when switching from 5120 to 997 samples per call. Both tests run
offline. Use an optimized build for latency and RSS measurements.

## Device placement

Automatic selection stays on CPU. Explicit Metal requests use hybrid placement.
The initial and two depthwise subsampling convolutions run on the host.
The pointwise projections, encoder, prediction network and joiner run on
the device. A missing device kernel fails the graph instead of silently
rescheduling it on CPU.

On Apple Silicon, run the ignored real_metal_session_reset test with the
same fixture and pack as real_stream. It checks the production dispatch
path, warm-up, reset, partial and final results, and GGML compute placement.
For a shared-runtime isolation check, set NEMOTRON_SECOND_PCM to a different
speech fixture and NEMOTRON_PROVIDER to cpu or metal. Run real_interleaved_streams
to compare both streams against isolated token and frame sequences.

## Local conversion

Use a local copy of the [upstream checkpoint](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
and an unused output path. The command performs no network access.

```sh
openasr model-pack import nemotron-streaming ./checkpoint ./nemotron-q8.oasr \
  --package-id nemotron-streaming --quantization q8-0
```

Local conversion verifies structure and tensor layout. It does not grant
the pack an official catalog signature.
