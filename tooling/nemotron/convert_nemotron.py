#!/usr/bin/env python3
"""Convert pinned Sortformer v3 GGUF weights to a local auxiliary .oasr.

Requires gguf 0.19.0 and numpy. Inputs must already exist locally. Verify the
model license before distributing any derived weights.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import gguf
import numpy as np

MODEL = "nemotron-3-diarization"
NVIDIA = "nvidia/Nemotron-3-Diarization"
REFERENCE = "audio-cpp/Nemotron-3-Diarization-GGUF"
SOURCES = {
    NVIDIA: (
        "52a432672732425e4c19765b9fec9b5810e6f4ba",
        "08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1",
    ),
    REFERENCE: (
        "647d39feaa0e91dca5ce355a95403837b76dff56",
        "84f6f0f12b9ecf2615548427e884534a72fedbca32d00872d95c0f72a078c953",
    ),
}


def canonical_name(name):
    """Follow NVIDIA's tensor names and omit the extra 384-wide head absent from the NVIDIA export."""
    if not name.startswith("sortformer_modules."):
        return name
    name = name.removeprefix("sortformer_modules.")
    if name in {"hidden_to_spks.bias", "hidden_to_spks.weight"}:
        return None
    if name.startswith(("first_hidden_to_hidden.", "single_hidden_to_spks.", "activity_head.")):
        return "head." + name
    return name


def output_type(name, quant):
    kind = gguf.GGMLQuantizationType
    if name == "subpixel_upsample.weight":
        return kind.F16
    if name in {"encoder.pre_encode.proj.weight", "encoder_proj.weight"} or re.fullmatch(
        r"encoder\.layers\.\d+\.(attn\.(w_qkv|out_proj)|ffn\.net\.[03])\.weight", name
    ):
        return {"fp16": kind.F16, "q8_0": kind.Q8_0}[quant]
    return kind.F32


def convert(source: Path, out: Path, quant: str):
    if quant not in ("fp16", "q8_0"):
        raise ValueError("unsupported output precision")
    origin = NVIDIA if quant == "q8_0" else REFERENCE
    revision, expected = SOURCES[origin]
    if out.suffix != ".oasr" or out.exists():
        raise ValueError("expected a new .oasr output")
    commit = os.environ.get("OPENASR_BUILD_COMMIT")
    if commit and not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("invalid OPENASR_BUILD_COMMIT")
    # Snapshot the input before parsing so the reader sees only pinned bytes.
    with TemporaryDirectory(dir=out.parent) as work:
        frozen = Path(work) / "input.gguf"
        digest = hashlib.sha256()
        with source.open("rb") as inp, frozen.open("xb") as target:
            while block := inp.read(1024 * 1024):
                digest.update(block)
                target.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"expected {origin} at {revision}, SHA-256 {expected}")
        reader = gguf.GGUFReader(frozen)
        temp = Path(work) / "output"
        writer = gguf.GGUFWriter(temp, MODEL)
        fields = {
            "openasr.package.version": "1",
            "openasr.model.family": "nemotron-diarization",
            "openasr.model.architecture": MODEL,
            "openasr.model.id": MODEL,
            "openasr.quantization": quant,
            "openasr.source.name": origin,
            "openasr.source.revision": revision,
            "openasr.source.sha256": expected,
            "openasr.license.name": "OpenMDW-1.1",
            "openasr.license.source": f"https://huggingface.co/{NVIDIA}/blob/{SOURCES[NVIDIA][0]}/README.md",
            "nemotron.tensor_schema": "sortformer-v3",
        }
        if commit:
            fields["openasr.build.commit"] = commit
        for key, val in fields.items():
            writer.add_string(key, val)
        writer.add_uint32("nemotron.sample_rate", 16000)
        writer.add_uint32("nemotron.speakers", 8)
        names = set()
        for tensor in reader.tensors:
            name = canonical_name(tensor.name)
            if name is None:
                continue
            names.add(name)
            dtype = output_type(name, quant)
            values = gguf.dequantize(tensor.data, tensor.tensor_type)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite tensor {name}")
            if dtype == tensor.tensor_type:
                data = tensor.data
            elif dtype == gguf.GGMLQuantizationType.F32:
                data = values.astype(np.float32)
            elif dtype == gguf.GGMLQuantizationType.F16:
                with np.errstate(over="raise"):
                    data = values.astype(np.float16)
            else:
                raise ValueError(f"unexpected conversion for {name}")
            writer.add_tensor(name, data, raw_dtype=dtype)
        if len(names) != 360:
            raise ValueError("incomplete Sortformer v3 tensor set")
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        os.link(temp, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source", type=Path)
    inputs.add_argument("--source-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--quant", required=True, choices=("fp16", "q8_0", "q8-0"))
    args = parser.parse_args()
    quant = args.quant.replace("-", "_")
    source = args.source
    if args.source_dir:
        source = args.source_dir / (
            "nvidia/Nemotron-3-Diarization.q8_0.gguf" if quant == "q8_0"
            else "nemotron-3-diarization-bf16.gguf"
        )
    convert(source, args.out, quant)
