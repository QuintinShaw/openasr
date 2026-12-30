#!/usr/bin/env python3
"""Freeze/run Qwen pilot cells with local packs only. No measurement by default."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[2]
BASE = "657d3905babfe2864e0fae958fdfece90e4f6257"
PACKS = {
    "small-q8": "qwen3-asr-0.6b",
    "large-q8": "qwen3-asr-1.7b",
    "large-fp16": "qwen3-asr-1.7b",
    "rumble-q8": "rumble-2-flash",
    "aligner": "qwen3-forced-aligner-0.6b",
}
AUDIO = {
    "short": ("jfk.wav", "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"),
    "medium": ("zh_sample.wav", "05cfba62e07d74cb7a90c3ba6f6aa185653d8da387c2f5df5f82172ec073340e"),
    "long": ("longform_en_zh.wav", "a1fa784a965ae48b09ffe532d27a485d58d8ea3f05a9853f799b3cbf85d8f8ac"),
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cells(mode):
    for slot, device in itertools.product(list(PACKS)[:3], ("cpu", "metal")):
        if mode == "evidence":
            for scenario, clip, width in [
                ("file", "short", 1), ("words", "short", 1), ("hotwords", "short", 1),
                ("reject-language", "short", 1), ("prompt", "short", 1),
                ("sliced", "long", 1), ("stream", "short", 1),
                ("cancel", "short", 1), ("file", "short", 2), ("file", "short", 4),
                ("words", "short", 2), ("cancel", "short", 2),
            ]:
                yield slot, device, scenario, clip, width
        else:
            for clip in AUDIO:
                for width in (1, 2, 4):
                    yield slot, device, "sliced" if clip == "long" else "file", clip, width
                yield slot, device, "stream", clip, 1
    if mode == "evidence":
        for device in ("cpu", "metal"):
            yield "rumble-q8", device, "rumble", "short", 1
            yield "small-q8", device, "align", "short", 1


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def stats(values):
    return None if not values else dict(n=len(values), median=statistics.median(values),
                                       min=min(values), max=max(values), spread=max(values)-min(values))


def run_cell(case, binary, packs, output, mode, processes):
    slot, device, scenario, clip, width = case
    name = ".".join(map(str, case))
    argv = [str(binary), PACKS[slot], packs[slot]["path"], str(ROOT / "fixtures" / AUDIO[clip][0]),
            device, scenario, str(width), mode, "4" if mode == "measure" else "1"]
    # Use explicit pack paths, and do not inherit OPENASR toggles or
    # credentials from the invoking shell.
    env = {key: os.environ[key] for key in ("PATH", "LANG") if key in os.environ}
    env["OPENASR_GGML_BACKEND"] = device
    if scenario == "align":
        env["OPENASR_FORCED_ALIGNER_PACK"] = packs["aligner"]["path"]
    if mode == "evidence":
        env["OPENASR_SERVE_BATCH_TRACE"] = "1"
    runs = []
    for index in range(processes):
        with tempfile.TemporaryDirectory(prefix="openasr-qwen-baseline-") as home:
            Path(home, ".qwen-baseline-sandbox").touch()
            env.update(OPENASR_HOME=home, HOME=home, TMPDIR=home)
            try:
                p = subprocess.run(["nice", "-n", "15", *argv], env=env, cwd=ROOT,
                                   capture_output=True, text=True, timeout=900, check=False)
            except subprocess.TimeoutExpired:
                runs.append({"error": "probe timed out"})
                continue
        (output / f"{name}.{index}.stderr").write_text(p.stderr)
        result = next((line[14:] for line in p.stdout.splitlines() if line.startswith("QWEN_BASELINE ")), None)
        runs.append(json.loads(result) if p.returncode == 0 and result else
                    {"error": "no successful probe result", "exit": p.returncode})
    summary = {}
    gaps = set()
    if mode == "measure":
        rows = [r["rows"] for r in runs if "rows" in r]
        summary = {
            "cold_wave_ms": stats([r[0]["wall_ms"] for r in rows]),
            "warm_wave_ms": stats([statistics.median(v["wall_ms"] for v in r[1:]) for r in rows]),
            "process_peak_rss_bytes": stats([r["peak_rss_bytes"] for r in runs if r.get("peak_rss_bytes")]),
            "first_visible_ms": stats([statistics.median(samples) for r in rows
                                      if (samples := [v["first_visible_ms"] for v in r[1:] if v.get("first_visible_ms") is not None])]),
        }
        if summary["first_visible_ms"] is None:
            gaps.add("no incremental text event for this file/batch entry point")
    rows = [row for run in runs for row in run.get("rows", [])]
    requests = [r for row in rows for r in row.get("requests", [])]
    if scenario == "cancel":
        for row in rows:
            canceled = row["canceled_wave"]["requests"]
            recovered = row["recovery_wave"]["requests"]
            if not canceled[0]["outcome"].get("canceled") or any("result" not in r["outcome"] for r in canceled[1:] + recovered):
                gaps.add("typed pre-admission cancellation or recovery missing")
    if scenario == "reject-language":
        if not requests or any(r["outcome"].get("unsupported_option") != "language" for r in requests):
            gaps.add("probe/request failed")
    else:
        if mode == "evidence" and requests and any(not r["evidence"]["token_steps"] or r["evidence"]["invalid_trace"] for r in requests):
            gaps.add("no complete per-request token trace on this route")
        if any("error" in r["outcome"] for r in requests):
            gaps.add("probe/request failed")
    if any("error" in r for r in runs):
        gaps.add("probe/request failed")
    if scenario == "words" and any(not any(w.get("confidence") is not None
            for s in r["outcome"].get("result", {}).get("segments", []) for w in s.get("words", [])) for r in requests):
        gaps.add("no word confidence observed")
    if scenario == "sliced" and any((r["outcome"].get("result", {}).get("chunks") or 0) < 2 for r in requests):
        gaps.add("multiple slices not observed")
    if width > 1:
        gaps.add("submitted width is not proof of device batch width; inspect lifecycle and stderr")
    return {"case": case, "summary": summary, "gaps": sorted(gaps), "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "evidence", "measure"))
    parser.add_argument("--packs", type=Path, help="JSON: slot -> {path, sha256}, from trusted local records")
    parser.add_argument("--binary", type=Path, help="locally built qwen_baseline example")
    parser.add_argument("--output", type=Path, help="new directory under the worktree's target/")
    parser.add_argument("--filter", default="", help="select labels containing this text (diagnosis only)")
    parser.add_argument("--exclusive", action="store_true", help="acknowledge no other heavy workload")
    parser.add_argument("--locked", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode == "plan":
        print(json.dumps({m: list(cells(m)) for m in ("evidence", "measure")}, indent=2))
        return 0
    if sys.platform != "darwin" or not all((args.packs, args.binary, args.output)):
        parser.error("running requires macOS, --packs, --binary and --output")
    if args.mode == "measure" and not args.exclusive:
        parser.error("measurement requires an exclusive machine window")
    if not args.locked:
        os.execv("/usr/bin/lockf", ["lockf", "-k", "/tmp/openasr-heavy.lock", sys.executable, *sys.argv, "--locked"])
    processes = subprocess.check_output(["ps", "ax", "-o", "command="], text=True).splitlines()
    if any(any(word in row.split() for word in ("modelbench", "hyperfine", "perf_gate_probe")) or
           "tooling/modelbench/bench.py" in row for row in processes):
        parser.error("other modelbench or performance probe is running")
    selected = [c for c in cells(args.mode) if args.filter in ".".join(map(str, c))]
    if not selected:
        parser.error("filter matches no case")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "target"):
        parser.error("--output must be beneath the worktree's target/")
    required = {c[0] for c in selected} | {"aligner" for c in selected if c[2] == "align"}
    packs = json.loads(args.packs.read_text())
    for slot in required:
        pack = packs[slot]
        path = Path(pack["path"]).resolve(strict=True)
        if path.suffix != ".oasr" or sha256(path) != pack["sha256"]:
            parser.error(f"trusted local pack digest mismatch: {slot}")
        pack["path"] = str(path)
    audio = {}
    for key, (filename, digest) in AUDIO.items():
        path = ROOT / "fixtures" / filename
        if sha256(path) != digest:
            parser.error(f"audio fixture digest mismatch: {filename}")
        with wave.open(str(path)) as wav:
            audio[key] = dict(sha256=digest, seconds=wav.getnframes()/wav.getframerate())
    binary = args.binary.resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    metadata = dict(source=git("rev-parse", "HEAD"), ggml=git("rev-parse", "HEAD:crates/openasr-core/third_party/openasr-ggml"),
                    reference=BASE, dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                    host=os.uname()._asdict() if hasattr(os.uname(), "_asdict") else list(os.uname()),
                    binary_sha256=sha256(binary), audio=audio, packs={key: packs[key]["sha256"] for key in sorted(required)},
                    inference_threads_requested=4, mode=args.mode)
    bad = False
    with (output / "baseline.jsonl").open("w") as stream:
        print(json.dumps({"metadata": metadata}), file=stream, flush=True)
        for case in selected:
            row = run_cell(case, binary, packs, output, args.mode, 5 if args.mode == "measure" else 1)
            print(json.dumps(row), file=stream, flush=True)
            bad |= "probe/request failed" in row["gaps"]
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
