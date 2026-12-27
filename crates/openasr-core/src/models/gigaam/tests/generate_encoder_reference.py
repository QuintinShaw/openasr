"""Generate official RNNT 1/2/1 encoder-stack intermediate references.

Usage: python3 generate_encoder_reference.py OFFICIAL_RNNT_DIR OUTPUT_DIR
Requires PyTorch, safetensors and numpy. Only execute trusted upstream source.
"""
import argparse
import ast
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F


def sequence(size, salt):
    return torch.tensor([((i * 7 + salt) % 17 - 8) / 10 for i in range(size)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    path = args.source / "modeling_gigaam.py"
    names = {"SwishL", "SwishR", "_zap_activation", "RMSNormTorch", "RmsNorm", "OrthogonalLinear", "ActivationAndLinear", "apply_rope", "ZapformerAttention", "ZapformerFeedForward", "ZapformerConvolution", "ZapformerLayer", "ZapformerStack"}
    nodes = [node for node in ast.parse(path.read_text()).body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    namespace = {"torch": torch, "nn": nn, "Tensor": Tensor, "F": F, "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    args.output.mkdir(parents=True, exist_ok=True)
    def save(name, value):
        (args.output / f"{name}.f32").write_bytes(value.contiguous().numpy().astype("<f4", copy=False).tobytes())
    x = sequence(768 * 3, 8).reshape(1, 3, 768)
    x = F.pad(x, (0, 0, 0, 1))
    valid = torch.tensor([[True, True, False, False]])
    allowed = torch.ones(4, 4, dtype=torch.bool)
    table = "model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000."
    with safe_open(args.source / "model.safetensors", framework="pt", device="cpu") as source, torch.no_grad():
        for index, (factor, dim, layers, heads, kernel) in enumerate([(1,768,4,12,5),(2,1024,11,16,0),(1,768,4,12,5)]):
            stack = namespace["ZapformerStack"](768 * factor, dim, layers, heads, 32, 32, 4, kernel, -1, 0, None, activation="SiLU").eval()
            prefix = f"model.encoder.encoder.encoders.{index}."
            for name, parameter in stack.named_parameters():
                parameter.data.copy_(source.get_tensor(prefix + name).float())
            if factor > 1:
                x = x * valid.unsqueeze(-1)
            x = x.reshape(1, -1, 768 * factor)
            frames = x.shape[1]
            cos = source.get_tensor(table + "cos")[:, :, :frames, :].float()
            sin = source.get_tensor(table + "sin")[:, :, :frames, :].float()
            def capture(value, layer):
                save(f"stack-{index}-layer-{layer}", value)
                return value
            x = stack(x, cos, sin, valid[:, ::factor], allowed[::factor, ::factor], layer_hook=capture)
            x = x.reshape(1, -1, 768)
            save(f"stack-{index}", x)
        norm = namespace["RmsNorm"]()
        norm.scale.copy_(source.get_tensor("model.encoder.encoder.out_norm.scale").float())
        norm.eps.copy_(source.get_tensor("model.encoder.encoder.out_norm.eps").float())
        save("encoder", norm(x[:, :3]))


if __name__ == "__main__":
    main()
