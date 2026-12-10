#!/usr/bin/env python3
"""Export a Cohere Transcribe 2 reference from local official Transformers files.

Use a local snapshot of the named upstream checkpoint at its pinned revision.
The snapshot needs the model, processor and tokenizer artifacts. The command
runs offline. --prepare-only validates the input and JSON schema without loading
model weights or running generation.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path

TRANSFORMERS_COMMIT = "5cae48904109d566abca842923786e7fd63fd16c"
CHECKPOINTS = {
    "full": ("CohereLabs/cohere-transcribe-2.0", "48365bd792a8542f8a833ee468c261106a9dc80d"),
    "nano": ("CohereLabs/cohere-transcribe-2.0-nano", "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"),
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def transformers_commit() -> str:
    direct_url = metadata.distribution("transformers").read_text("direct_url.json")
    commit = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
    if commit != TRANSFORMERS_COMMIT:
        raise RuntimeError(f"Install Transformers from Git at commit {TRANSFORMERS_COMMIT}")
    return commit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CHECKPOINTS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local pinned checkpoint snapshot")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--language", default="auto", help="Language code, or auto")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    options = parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    commit = transformers_commit()
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    config_path = options.checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    width = 1280 if options.model == "full" else 768
    if config.get("model_type") != "cohere_asr_v2" or config["encoder_config"]["hidden_size"] != width:
        raise ValueError(f"Invalid Cohere Transcribe 2 {options.model} checkpoint configuration")
    processor = AutoProcessor.from_pretrained(options.checkpoint, local_files_only=True)
    language = None if options.language == "auto" else options.language
    inputs = processor.apply_transcription_request(str(options.audio), language=language, transcript_mode="verbatim")
    repository, revision = CHECKPOINTS[options.model]
    result = {
        "schema": "openasr.cohere-v2.reference.v1",
        "stage": "prepared" if options.prepare_only else "generated",
        "checkpoint": {"repository": repository, "expected_revision": revision, "config_sha256": sha256(config_path)},
        "implementation": {"transformers_commit": commit, "torch_version": torch.__version__},
        "audio": {"sha256": sha256(options.audio)},
        "language_request": options.language,
        "transcript_mode": "verbatim",
        "inputs": {
            "prompt_token_ids": inputs["decoder_input_ids"].tolist(),
            "audio_chunk_index": inputs["audio_chunk_index"],
            "tensor_shapes": {name: list(tensor.shape) for name, tensor in inputs.items() if torch.is_tensor(tensor)},
        },
    }
    if not options.prepare_only:
        weights = options.checkpoint / "model.safetensors"
        result["checkpoint"]["weights_sha256"] = sha256(weights)
        dtype = getattr(torch, options.dtype)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            options.checkpoint, local_files_only=True, dtype=dtype, low_cpu_mem_usage=True
        ).to(options.device).eval()
        inputs = inputs.to(options.device, dtype=model.dtype)
        with torch.inference_mode():
            sequences = model.generate(**inputs, do_sample=False, num_beams=1, return_dict_in_generate=False)
        result["generation"] = {
            "device": str(model.device),
            "dtype": str(model.dtype),
            "do_sample": False,
            "num_beams": 1,
            "sequence_token_ids": sequences.tolist(),
            "transcripts": processor.decode(
                sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
            ),
        }
    with options.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
