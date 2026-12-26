#!/usr/bin/env python3
"""Export the encoder subset of an OmniASR LLM checkpoint as fp32 safetensors.

Stage 1 of the two-stage import. The Rust importer in
crates/openasr-core/src/models/omnilingual_llm/package_import.rs consumes
the safetensors file this script writes. Only encoder tensors are kept:
frontend, positional convolution, encoder layers, final encoder norm, and
the projection. The output must hold exactly 423 tensors for the 300M v2
checkpoint format.

Usage:
  convert_omnilingual_llm_encoder.py CHECKPOINT OUTPUT.safetensors
      [--config-name 300m_v2]

Requires the upstream omnilingual-asr and fairseq2 packages on PYTHONPATH.
"""
import argparse

ENCODER_PREFIXES = ("encoder_frontend.", "encoder_proj.", "encoder.")
EXPECTED_ENCODER_TENSORS = 423


def export_encoder_safetensors(checkpoint_path, output_path, config_name):
    import fairseq2
    import torch
    from fairseq2.runtime.config_registry import get_config
    from omnilingual_asr.models.wav2vec2_llama.config import Wav2Vec2LlamaConfig
    from omnilingual_asr.models.wav2vec2_llama.interop import (
        convert_wav2vec2_llama_state_dict,
    )
    from safetensors.torch import save_file

    container = fairseq2.init_fairseq2()
    config = get_config(container, Wav2Vec2LlamaConfig, config_name)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", mmap=True, weights_only=True
    )
    state_dict = convert_wav2vec2_llama_state_dict(dict(checkpoint["model"]), config)
    del checkpoint
    filtered = {
        name: tensor.detach().to(torch.float32).contiguous()
        for name, tensor in state_dict.items()
        if name.startswith(ENCODER_PREFIXES)
    }
    del state_dict
    if len(filtered) != EXPECTED_ENCODER_TENSORS:
        raise SystemExit(
            f"expected {EXPECTED_ENCODER_TENSORS} encoder tensors, "
            f"found {len(filtered)}"
        )
    save_file(filtered, output_path, metadata={"format": "pt"})
    print(f"wrote {len(filtered)} tensors to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Path to the OmniASR LLM .pt checkpoint")
    parser.add_argument("output", help="Path of the safetensors file to write")
    parser.add_argument(
        "--config-name",
        default="300m_v2",
        help="Upstream Wav2Vec2LlamaConfig name (default: 300m_v2)",
    )
    args = parser.parse_args()
    export_encoder_safetensors(args.checkpoint, args.output, args.config_name)


if __name__ == "__main__":
    main()
