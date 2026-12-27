"""Generate the isolated official RNNT layer-0 attention parity reference.

Usage: python3 generate_attention_reference.py OFFICIAL_RNNT_DIR OUTPUT_F32
Requires PyTorch, safetensors and numpy. The output is little-endian F32, not a
model artifact. Run only on a trusted, frozen upstream Python source file.
"""
import argparse
import ast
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
    tree = ast.parse(path.read_text())
    names = {"RMSNormTorch", "ZapformerAttention", "apply_rope"}
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    namespace = {"torch": torch, "nn": nn, "Tensor": Tensor, "F": F}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    attention = namespace["ZapformerAttention"](768, 12, 32, 32, 0).eval()
    prefix = "model.encoder.encoder.encoders.0.layers.0.self_attn."
    table = "model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000."
    with safe_open(args.source / "model.safetensors", framework="pt", device="cpu") as source:
        for name, parameter in attention.named_parameters():
            parameter.data.copy_(source.get_tensor(prefix + name).float())
        cos = source.get_tensor(table + "cos")[:, :, :3, :].float()
        sin = source.get_tensor(table + "sin")[:, :, :3, :].float()
        xq = sequence(768 * 3, 8).reshape(1, 3, 768)
        xv = sequence(768 * 3, 9).reshape(1, 3, 768)
        mask = (torch.arange(3) >= 2)[None, None, :].expand(1, 3, 3)
        with torch.no_grad():
            result = attention(xq, xv, cos, sin, mask).contiguous()
        args.output.write_bytes(result.numpy().astype("<f4", copy=False).tobytes())


if __name__ == "__main__":
    main()
