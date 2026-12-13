"""Build an unsigned Windows HIP DLL and record only the build and binary measurements."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def targets(count: int) -> list[str]:
    matrix = Path(__file__).with_name("release_binaries_matrix.json")
    arches = [
        row["hip_gpu_target"]
        for row in json.loads(matrix.read_bytes())
        if row.get("provider") == "hip" and row["distribution"] == "plugin"
    ]
    if len(arches) != 14 or len(set(arches)) != len(arches):
        raise ValueError("unexpected HIP matrix")
    if count == len(arches):
        return arches
    group = sorted(arch for arch in arches if arch.startswith("gfx110"))
    if count not in (1, 2, 4) or len(group) != 4:
        raise ValueError("unknown control group")
    return group[:count]


def main() -> None:
    arches = targets(int(sys.argv[1]))
    os.environ["OPENASR_HIP_GPU_TARGETS"] = ";".join(arches)
    print("HIP targets", arches, flush=True)
    started = time.monotonic()
    command = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "-p",
        "openasr-plugin-build",
        "--features",
        "release-plugin,hip",
    ]
    release = Path("target/release")
    with subprocess.Popen(command) as build:
        while True:
            try:
                if build.wait(timeout=120):
                    raise SystemExit(build.returncode)
                break
            except subprocess.TimeoutExpired:
                logs = (release / "build").glob(
                    "openasr-plugin-build-*/out/openasr-ggml-build/.ninja_log"
                )
                done = sum(len(log.read_bytes().splitlines()) - 1 for log in logs)
                print(
                    f"{time.monotonic() - started:.0f}s, {done} Ninja outputs",
                    flush=True,
                )
    elapsed = time.monotonic() - started
    pack = release / "openasr-backend-packs/hip"
    manifest = json.loads((pack / "openasr-backend-build-v1.json").read_bytes())
    if manifest["backend_targets"]["hip"] != arches:
        raise ValueError("compiled target list differs from request")
    plugin = pack / "ggml-hip.dll"
    with plugin.open("rb") as src:
        if src.read(2) != b"MZ":
            raise ValueError("expected a PE file")
    result = {
        "commit": os.environ["GITHUB_SHA"],
        "ggml": subprocess.check_output(
            [
                "git",
                "-C",
                "crates/openasr-core/third_party/openasr-ggml",
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip(),
        "image": os.environ.get("ImageVersion"),
        "cpus": os.cpu_count(),
        "arches": arches,
        "build_seconds": elapsed,
        "dll_bytes": plugin.stat().st_size,
        "host_abi": manifest["host_abi"],
    }
    with plugin.open("rb") as src:
        digest = hashlib.sha256()
        while block := src.read(1024 * 1024):
            digest.update(block)
        result["sha256"] = digest.hexdigest()
    output = Path("measurement")
    output.mkdir()
    shutil.copyfile(plugin, output / plugin.name)
    for name in ("openasr-backend-host-abi-v1.json", "openasr-backend-build-v1.json"):
        shutil.copyfile(pack / name, output / name)
    (output / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Cargo {elapsed:.2f}s, one DLL {result['dll_bytes']} bytes, SHA-256 {result['sha256']}"
    )


if __name__ == "__main__":
    main()
