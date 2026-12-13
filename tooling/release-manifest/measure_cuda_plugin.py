"""Build an unsigned Windows CUDA DLL and record only the build and binary measurements."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def targets(layout: str) -> list[str]:
    matrix = Path(__file__).with_name("release_binaries_matrix.json")
    arches = [
        row["cuda_gpu_target"]
        for row in json.loads(matrix.read_bytes())
        if row.get("provider") == "cuda" and row["distribution"] == "plugin"
    ]
    if arches != ["75", "80", "86", "89", "90", "120"]:
        raise ValueError("unexpected CUDA matrix")
    if layout != "family":
        raise ValueError("only the screened native layout is allowed")
    return [a for a in arches if a not in {"86", "89"}]


def native_logs(release: Path) -> list[Path]:
    # Cargo may separate the package name and fingerprint into two path components.
    return [
        p
        for p in (release / "build").rglob(".ninja_log")
        if p.parent.name == "openasr-ggml-build" and p.parent.parent.name == "out"
    ]


def compile_times(release: Path) -> list[dict]:
    all_logs = native_logs(release)
    if len(all_logs) != 1:
        print("No unique Ninja log. Whole build time only.")
        return []
    (log,) = all_logs
    phases = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        start, end, _, item, _ = line.split("\t")
        if item.endswith((".cu.obj", ".cu.o")):
            phases.append(
                {"file": Path(item).name, "start_ms": int(start), "end_ms": int(end)}
            )
    print(len(phases), "CUDA source files")
    return phases


def main() -> None:
    layout, mode = sys.argv[1:]
    arches = targets(layout)
    nvcc = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    if "release 12.8," not in nvcc or mode != "real":
        raise ValueError("expected CUDA 12.8 and native-only code")
    if os.environ.get("NVCC_PREPEND_FLAGS") or os.environ.get("NVCC_APPEND_FLAGS"):
        raise ValueError("unexpected external compiler override")
    os.environ["NVCC_PREPEND_FLAGS"] = "--compress-mode=size"
    requested = [arch + "-real" for arch in arches]
    print(nvcc, mode, flush=True)
    os.environ["OPENASR_CUDA_GPU_TARGETS"] = ";".join(requested)
    print("CUDA targets", arches, flush=True)
    started = time.monotonic()
    command = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "-p",
        "openasr-plugin-build",
        "--features",
        "release-plugin,cuda",
    ]
    release = Path("target/release")
    with subprocess.Popen(command) as build:
        while True:
            try:
                if build.wait(timeout=120):
                    raise SystemExit(build.returncode)
                break
            except subprocess.TimeoutExpired:
                logs = native_logs(release)
                done = sum(len(log.read_bytes().splitlines()) - 1 for log in logs)
                print(
                    f"{time.monotonic() - started:.0f}s, {done} Ninja outputs",
                    flush=True,
                )
    elapsed = time.monotonic() - started
    pack = release / "openasr-backend-packs/cuda"
    manifest = json.loads((pack / "openasr-backend-build-v1.json").read_bytes())
    if manifest["backend_targets"]["cuda"] != ["sm_" + arch for arch in requested]:
        raise ValueError("compiled target list differs from request")
    plugin = pack / "ggml-cuda.dll"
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
        "cmake_targets": requested,
        "profile": compile_times(release),
        "nvcc": nvcc,
        "layout": layout,
        "mode": mode,
        "nvcc_override": os.environ.get("NVCC_PREPEND_FLAGS", ""),
        "build_seconds": elapsed,
        "dll_bytes": plugin.stat().st_size,
        "host_abi": manifest["host_abi"],
    }
    with plugin.open("rb") as src:
        digest = hashlib.sha256()
        while block := src.read(1024 * 1024):
            digest.update(block)
        result["sha256"] = digest.hexdigest()
    output = Path("measurement") / layout
    output.mkdir(parents=True)
    shutil.copyfile(plugin, output / plugin.name)
    inspector = shutil.which("cuobjdump")
    if inspector:
        for kind in ("elf", "ptx"):
            info = subprocess.run(
                [inspector, f"--list-{kind}", plugin], capture_output=True, text=True
            )
            result[f"{kind}_inspection"] = info.returncode
            (output / f"{kind}.txt").write_text(
                info.stdout + info.stderr, encoding="utf-8"
            )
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
