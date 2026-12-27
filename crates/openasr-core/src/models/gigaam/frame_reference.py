"""Generate offline frame references from locally available official checkpoints."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("baseline", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
for kind in ("ctc", "rnnt"):
    name = f"gigaam_reference_{kind}"
    spec = importlib.util.spec_from_file_location(
        name, args.baseline / kind / "modeling_gigaam.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    model = mod.GigaAMModel.from_pretrained(
        str(args.baseline / kind),
        local_files_only=True,
        use_safetensors=True,
        device="cpu",
    ).eval()
    with torch.inference_mode():
        wav, length = model.model.prepare_wav(
            str(args.baseline / "audio/2277-149896-0026.flac")
        )
        encoded, lengths = model.model.forward(wav, length)
        frame_count = int(lengths[0])
        frames = encoded[0, :, :frame_count].transpose(0, 1).contiguous().float().cpu()
        frames.numpy().astype("<f4").tofile(args.output / f"{kind}-frames.f32")
        results = {}
        for head in ("raw", "e2e"):
            decoder = model.model.decodings[head]
            text, ids, times = decoder.decode(
                model.model.heads[head], encoded, lengths
            )[0]
            results[head] = {
                "text": text,
                "tokens": ids,
                "frames": times,
                "classes": len(decoder.tokenizer) + 1,
            }
            print(kind, head, frame_count, len(ids), repr(text), flush=True)
        (args.output / f"{kind}-reference.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
