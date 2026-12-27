"""Generate cached official frontend references for mono audio, offline only.

Usage: python generate_stream_frontend_reference.py MODEL_DIR AUDIO OUT_DIR 160|320|640
Run in the audited isolated upstream environment with trusted local source.
"""
import argparse
import importlib.util
import json
import socket
import sys
from pathlib import Path

import torch
import torchaudio
from torch.nn import functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("context_ms", type=int, choices=[160, 320, 640])
    p.add_argument("--feature-frames", type=int)
    args = p.parse_args()
    class NoNetwork(socket.socket):
        def connect(self, *args, **kwargs):
            raise RuntimeError("network disabled")
        def connect_ex(self, *args, **kwargs):
            raise RuntimeError("network disabled")
    socket.socket = NoNetwork
    torch.set_num_threads(4)
    spec = importlib.util.spec_from_file_location("audited_gigaam", args.source / "modeling_gigaam.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = module.GigaAMModel.from_pretrained(str(args.source), local_files_only=True, use_safetensors=True, device="cpu").eval()
    audio, rate = torchaudio.load(args.audio)
    if rate != 16000 or audio.shape[0] != 1:
        raise ValueError("expected mono 16 kHz audio")
    args.output.mkdir(parents=True, exist_ok=True)
    def save(name, tensor):
        (args.output / f"{name}.f32").write_bytes(tensor.detach().contiguous().numpy().astype("<f4", copy=False).tobytes())
    with torch.inference_mode():
        features, length = model.model.preprocessor(audio, torch.tensor([audio.shape[1]]))
        if args.feature_frames is not None:
            if not 0 < args.feature_frames <= features.shape[-1]:
                raise ValueError("invalid feature frame limit")
            features = features[:, :, :args.feature_frames].contiguous()
            length = torch.tensor([args.feature_frames])
        save("logmel", features.transpose(1, 2))
        chunk = args.context_ms // 40
        size = chunk * 4
        state = model.model.encoder.create_stream_state(chunk, 32)
        metadata = []
        for index, start in enumerate(range(0, int(length[0]), size)):
            count = min(size, int(length[0]) - start)
            packet = F.pad(features[:, :, start:start + count], (0, size - count))
            result, valid = model.model.encoder.frontend(packet.transpose(1, 2), torch.tensor([count]), state)
            save(f"{index:04d}-embeddings", result)
            for i, cache in enumerate(state.frontend):
                save(f"{index:04d}-cache-{i}", cache)
            metadata.append({"valid": count, "out_valid": int(valid[0])})
        (args.output / "shape.json").write_text(json.dumps({"frames": int(length[0]), "chunk": size, "steps": metadata}) + "\n")


if __name__ == "__main__":
    main()
