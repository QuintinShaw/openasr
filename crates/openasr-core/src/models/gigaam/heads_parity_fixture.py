import argparse
import importlib.util
import pathlib
import sys

import torch
from safetensors import safe_open

parser = argparse.ArgumentParser()
parser.add_argument("baseline", type=pathlib.Path)
parser.add_argument("output", type=pathlib.Path)
args = parser.parse_args()
base = args.baseline
s = importlib.util.spec_from_file_location(
    "gigaam_official", base / "rnnt/modeling_gigaam.py"
)
m = importlib.util.module_from_spec(s)
sys.modules[s.name] = m
s.loader.exec_module(m)
out = args.output
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)


def save(p, t):
    t.detach().contiguous().cpu().numpy().astype("<f4").tofile(p)


for family in ["ctc", "rnnt"]:
    with safe_open(base / family / "model.safetensors", framework="pt") as f:
        for head in ["raw", "e2e"]:
            prefix = "model.heads." + head + "."
            sd = {
                k[len(prefix) :]: f.get_tensor(k)
                for k in f.keys()
                if k.startswith(prefix)
            }
            for precision in ["f32", "f16"]:
                # F16 is an explicit rounded conversion of the official F32 head tensors.
                d = out / f"{family}-{head}-{precision}"
                d.mkdir(exist_ok=True)
                sd2 = {
                    k: (v.half().float() if precision == "f16" else v)
                    for k, v in sd.items()
                }
                if family == "ctc":
                    classes = sd2["decoder_layers.0.bias"].numel()
                    model = m.CTCHead(768, classes)
                    model.load_state_dict(sd2)
                    for k, v in sd2.items():
                        save(d / k, v)
                        if "weight" in k:
                            v.half().detach().cpu().numpy().astype("<f2").tofile(
                                d / (k + ".f16")
                            )
                    for n in range(2):
                        x = torch.sin(
                            torch.arange(768, dtype=torch.float32) * (0.013 + n * 0.007)
                        )
                        y = model.decoder_layers(x.reshape(1, 768, 1)).reshape(-1)
                        save(d / f"x{n}", x)
                        save(d / f"y{n}", y)
                else:
                    dec = m.RNNTDecoder(320, 1, 1025)
                    dec.load_state_dict(
                        {k[8:]: v for k, v in sd2.items() if k.startswith("decoder.")}
                    )
                    joint = m.RNNTJoint(768, 320, 320, 1025)
                    joint.load_state_dict(
                        {k[6:]: v for k, v in sd2.items() if k.startswith("joint.")}
                    )
                    for k, v in sd2.items():
                        save(d / k, v)
                        if "weight" in k:
                            v.half().detach().cpu().numpy().astype("<f2").tofile(
                                d / (k + ".f16")
                            )
                    for n in range(2):
                        state = (
                            torch.sin(torch.arange(320) * (0.01 + n * 0.003)).reshape(
                                1, 1, 320
                            )
                            * 0.2,
                            torch.cos(torch.arange(320) * (0.015 + n * 0.002)).reshape(
                                1, 1, 320
                            )
                            * 0.3,
                        )
                        if n == 0:
                            state = (
                                torch.zeros_like(state[0]),
                                torch.zeros_like(state[1]),
                            )
                        x = torch.sin(torch.arange(768) * (0.011 + n * 0.004))
                        label = None if n == 0 else torch.tensor([[17]])
                        pred, (h, c) = dec.predict(label, state)
                        enc = joint.enc(x)
                        pp = joint.pred(pred.reshape(-1))
                        y = joint.joint_net(enc + pp)
                        for k, v in [
                            ("x", x),
                            ("h0", state[0]),
                            ("c0", state[1]),
                            (
                                "emb",
                                torch.zeros(320)
                                if label is None
                                else dec.embed(label).reshape(-1),
                            ),
                            ("h", h),
                            ("c", c),
                            ("enc", enc),
                            ("pred", pp),
                            ("y", y),
                        ]:
                            save(d / f"{k}{n}", v)
print(out)
