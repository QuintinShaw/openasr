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
for quant in bf16 fp16; do
    python3 tooling/nemotron/convert_nemotron.py --source "$dir/bf16.gguf" --quant "$quant" --out "$dir/nemotron-3-diarization-$quant.oasr"
done
```

All three packs use NVIDIA's 360 tensor names and shapes. The audio.cpp export
includes an extra `hidden_to_spks` weight and bias absent from NVIDIA's graph.
The converter omits this pair and preserves the separate `single_hidden_to_spks`
layer. FP16 is converted from BF16, so it retains the source precision limits.
For local validation set `OPENASR_NEMOTRON_PACK` to one output path and run the
ignored Core test `real_pack_passes_auxiliary_preflight`. This verifies the pack
structure and routing. Backend support and diarization accuracy require separate
tests. These outputs are unsigned local artifacts.
