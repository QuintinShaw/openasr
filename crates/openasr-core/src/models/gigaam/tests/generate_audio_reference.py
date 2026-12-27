"""Generate official frontend and encoder reference outputs for local audio.

Run only with the audited upstream environment and trusted local checkpoint:
python generate_audio_reference.py OFFICIAL_DIR AUDIO_FILE OUTPUT_DIR
Outputs are F32 intermediates, not weights. No network access is needed.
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
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--valid-frames", type=int, default=None)
    args = parser.parse_args()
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
        raise ValueError("reference audio must be mono 16 kHz")
    args.output.mkdir(parents=True, exist_ok=True)
    def save(name, tensor):
        (args.output / f"{name}.f32").write_bytes(tensor.detach().contiguous().numpy().astype("<f4", copy=False).tobytes())
    encoder = model.model.encoder
    frontend = encoder.encoder_embed
    hooks = []
    valid_frames = None
    for index, name in enumerate(("conv1", "conv2", "conv3")):
        def capture(_module, _inputs, output, name=name, index=index):
            count = valid_frames
            for _ in range(index):
                count = (count + 1) // 2
            mask = torch.arange(output.shape[2], device=output.device) < count
            save(name, F.silu(output) * mask[None, None, :, None])
        hooks.append(getattr(frontend, name).register_forward_hook(capture))
    hooks.append(frontend.convnext.register_forward_hook(lambda _m, _i, out: save("convnext", out)))
    hooks.append(frontend.register_forward_hook(lambda _m, _i, out: save("embeddings", out[0])))
    for i, stack in enumerate(encoder.encoder.encoders):
        for j, layer in enumerate(stack.layers):
            hooks.append(layer.register_forward_hook(lambda _m, _i, out, i=i, j=j: save(f"stack-{i}-layer-{j}", out)))
    with torch.inference_mode():
        features, lengths = model.model.preprocessor(audio, torch.tensor([audio.shape[1]]))
        if args.frames is not None:
            if args.frames <= 0 or args.frames > features.shape[2]:
                raise ValueError("invalid physical frame count")
            features = features[:, :, :args.frames].contiguous()
        valid_frames = args.valid_frames if args.valid_frames is not None else features.shape[2]
        if valid_frames <= 0 or valid_frames > features.shape[2]:
            raise ValueError("invalid valid frame count")
        lengths = torch.tensor([valid_frames])
        save("logmel", features.transpose(1, 2))
        encoded, out_lengths = encoder(features, lengths)
        save("encoder", encoded.transpose(1, 2))
    for hook in hooks:
        hook.remove()
    (args.output / "shape.json").write_text(json.dumps({"frames": int(features.shape[2]), "valid_frames": valid_frames, "encoder_frames": int(out_lengths[0])}) + "\n")


if __name__ == "__main__":
    main()
