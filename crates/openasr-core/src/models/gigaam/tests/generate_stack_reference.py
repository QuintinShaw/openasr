"""Generate official RNNT stack-0 and per-layer F32 parity outputs.

Usage: python3 generate_stack_reference.py OFFICIAL_RNNT_DIR OUTPUT_DIR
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
    names = {"SwishL", "SwishR", "_zap_activation", "RMSNormTorch", "OrthogonalLinear", "ActivationAndLinear", "apply_rope", "ZapformerAttention", "ZapformerFeedForward", "ZapformerConvolution", "ZapformerLayer", "ZapformerStack"}
    nodes = [node for node in ast.parse(path.read_text()).body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    namespace = {"torch": torch, "nn": nn, "Tensor": Tensor, "F": F, "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    stack = namespace["ZapformerStack"](768, 768, 4, 12, 32, 32, 4, 5, -1, 0, None, activation="SiLU").eval()
    prefix = "model.encoder.encoder.encoders.0."
    table = "model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000."
    with safe_open(args.source / "model.safetensors", framework="pt", device="cpu") as source:
        for name, parameter in stack.named_parameters():
            parameter.data.copy_(source.get_tensor(prefix + name).float())
        cos = source.get_tensor(table + "cos")[:, :, :3, :].float()
        sin = source.get_tensor(table + "sin")[:, :, :3, :].float()
        x = sequence(768 * 3, 8).reshape(1, 3, 768)
        valid = torch.tensor([[True, True, False]])
        allowed = torch.ones(3, 3, dtype=torch.bool)
        context = valid[:, None].expand(1, 3, 3)
        outputs = {}
        def capture(value, index):
            outputs[f"layer-{index}"] = value
            return value
        with torch.no_grad():
            outputs["feed-forward"] = stack.layers[0].feed_forward1(x)
            outputs["convolution"] = stack.layers[0].conv_module(x, valid, context)
            outputs["stack"] = stack(x, cos, sin, valid, allowed, layer_hook=capture)
        args.output.mkdir(parents=True, exist_ok=True)
        for name, result in outputs.items():
            (args.output / f"{name}.f32").write_bytes(result.contiguous().numpy().astype("<f4", copy=False).tobytes())


if __name__ == "__main__":
    main()
