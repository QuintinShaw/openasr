# Nemotron 3 Diarization auxiliary packs

Use Python 3.10+ with NumPy and `gguf==0.19.0`. The converter runs offline.
Obtain the following inputs separately and check the [model license](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/README.md)
before use or redistribution. Each input is checked against a pinned SHA-256
before parsing.

* Save the [NVIDIA Q8_0 export](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/52a432672732425e4c19765b9fec9b5810e6f4ba/Nemotron-3-Diarization.q8_0.gguf) as `q8.gguf`.
* Save the [audio.cpp BF16 export](https://huggingface.co/audio-cpp/Nemotron-3-Diarization-GGUF/blob/647d39feaa0e91dca5ce355a95403837b76dff56/nemotron-3-diarization-bf16.gguf) as `bf16.gguf`.

Run from the repository root with an existing, writable fixture directory.

```sh
export OPENASR_SORTFORMER_FIXTURES=/path/to/fixtures
dir="$OPENASR_SORTFORMER_FIXTURES"
python3 tooling/nemotron/convert_nemotron_test.py
python3 tooling/nemotron/convert_nemotron.py --source "$dir/q8.gguf" --quant q8_0 --out "$dir/nemotron-3-diarization-q8_0.oasr"
python3 tooling/nemotron/convert_nemotron.py --source "$dir/bf16.gguf" --quant fp16 --out "$dir/nemotron-3-diarization-fp16.oasr"
```

Both packs use NVIDIA's 360 tensor names and shapes. The audio.cpp export
includes an extra `hidden_to_spks` weight and bias absent from NVIDIA's graph.
The converter omits this pair and preserves the separate `single_hidden_to_spks`
layer. FP16 is converted from BF16, so it retains the source precision limits.
For local validation set `OPENASR_NEMOTRON_PACK` to one output path and run the
ignored Core test `real_pack_passes_auxiliary_preflight`. This verifies the pack
structure and routing. Backend support and diarization accuracy require separate
tests. These outputs are unsigned local artifacts.

### Reproduce the file benchmark

Use a local 16 kHz mono little-endian float32 PCM file without a WAV header.
Run from the repository root with the pack override above. Select a backend
explicitly (cpu, metal, cuda, hip or vulkan). Build with the corresponding
feature for optional GPU backends. A mismatched actual provider fails the test.

```sh
export OPENASR_OFFLINE=1 OPENASR_GGML_BACKEND=cpu OPENASR_GGML_CPU_THREADS=4
export OPENASR_DIAR_PCM=/path/to/recording.pcm OPENASR_DIAR_RUNS=4
export OPENASR_DIAR_SCORES=/path/to/new-local-scores.f32
cargo test --locked --release -p openasr-core --lib offline_differential -- --ignored --nocapture
python3 tooling/nemotron/score_activity.py "$OPENASR_DIAR_SCORES" /path/to/labels.rttm RECORDING_ID --offset 0
```

The timer includes feature extraction, cache updates, inference and turn
assembly. Exclude load and report first and warm passes separately. The score
file contains one row of eight little-endian f32 probabilities per complete
10 ms frame. Use a private output path. Supply the excerpt offset in seconds.
Score at frame centers with a strict 0.5 threshold, no collar, overlap included
and one speaker mapping per recording. Pool errors by reference speaker time.
This metric measures activity, independent of ASR alignment and voice matching.

## Extending the FP16 release

Stage the original signed-catalog FP16 bytes and their matching metrics,
without reconverting them. Use the pinned NVIDIA source for Q8_0.
Run the normal conversion and preflight gates, then
`python3 tooling/publish-model/scripts/publish_model_targets.py --model nemotron-3-diarization --dry-run`.
The incremental path checks the original pack and both source headers. On an
authorized upload it adds only the model card and Q8_0 against the catalog's
parent revision. Retain FP16 as the recommended pull, preserve its metadata
and update both pinned URLs. Verify each pack before signing the next epoch.
Use `nemotron-3-diarization:q8` for the optional quant after publication.
