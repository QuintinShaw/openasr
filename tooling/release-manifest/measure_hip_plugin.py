"""Build an unsigned Windows HIP DLL and record only the build and binary measurements."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def targets(layout: str) -> list[str]:
    matrix = Path(__file__).with_name("release_binaries_matrix.json")
    arches = [
        row["hip_gpu_target"]
        for row in json.loads(matrix.read_bytes())
        if row.get("provider") == "hip" and row["distribution"] == "plugin"
    ]
    if len(arches) != 14 or len(set(arches)) != len(arches):
        raise ValueError("unexpected HIP matrix")
    generic = ["gfx10-3-generic", "gfx11-generic", "gfx12-generic"]
    if layout == "generic":
        return generic
    if layout == "mixed":
        special = [arch for arch in arches if arch.startswith("gfx115")]
        if len(special) != 4:
            raise ValueError("unexpected RDNA 3.5 target count")
        return generic + special
    if layout == "all":
        return arches
    families = ("gfx103", "gfx110", "gfx115", "gfx120")
    groups = {
        k: sorted(arch for arch in arches if arch.startswith(k)) for k in families
    }
    if [len(groups[k]) for k in families] != [4, 4, 4, 2]:
        raise ValueError("unexpected HIP families")
    groups.update(
        {
            "single": groups["gfx110"][:1],
            "pair": groups["gfx110"][:2],
            "early": groups["gfx103"] + groups["gfx110"],
            "late": groups["gfx115"] + groups["gfx120"],
        }
    )
    return groups[layout]


def compressed_bundles(plugin: Path) -> int:
    # Check the actual data section. A compiler option alone is not proof
    # that the selected CMake path passed it to the device compiler.
    with (
        plugin.open("rb") as src,
        mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        pe = int.from_bytes(data[60:64], "little")
        if data[pe : pe + 4] != b"PE\0\0":
            raise ValueError("expected a PE image")
        start = pe + 24 + int.from_bytes(data[pe + 20 : pe + 22], "little")
        for i in range(int.from_bytes(data[pe + 6 : pe + 8], "little")):
            header = start + 40 * i
            if data[header : header + 8] != b".hip_fat":
                continue
            offset = int.from_bytes(data[header + 20 : header + 24], "little")
            if data[offset : offset + 4] != b"CCOB":
                raise ValueError("expected compressed offload bundles")
            return int.from_bytes(data[offset + 4 : offset + 6], "little")
    raise ValueError("missing HIP offload section")


def device_macros(arches: list[str]) -> dict[str, list[str]]:
    compiler = Path(os.environ["HIP_PATH"]) / "bin/clang.exe"
    shader = Path("target/arch_probe.hip")
    shader.parent.mkdir(exist_ok=True)
    shader.write_text("// Print target predefines only.\n", encoding="utf-8")
    records = {}
    for arch in dict.fromkeys([*arches, "gfx1030", "gfx1100", "gfx1151", "gfx1200"]):
        macros = subprocess.check_output(
            [
                str(compiler),
                "-x",
                "hip",
                "-nogpuinc",
                "-nogpulib",
                "--offload-device-only",
                "--offload-arch=" + arch,
                "-E",
                "-dM",
                str(shader),
            ],
            text=True,
        )
        selected = sorted(
            line
            for line in macros.splitlines()
            if line.startswith(
                (
                    "#define __GFX",
                    "#define __gfx",
                    "#define __AMDGCN",
                    "#define __HIP_DEVICE_COMPILE__",
                )
            )
        )
        if not any(
            line.startswith("#define __HIP_DEVICE_COMPILE__") for line in selected
        ):
            raise ValueError(f"expected device compilation for {arch}")
        records[arch] = selected
        print(arch, selected, flush=True)
    return records


def main() -> None:
    layout = sys.argv[1]
    arches = targets(layout)
    if os.environ.get("CXXFLAGS"):
        raise ValueError("unexpected external C++ compiler flags")
    os.environ["CXXFLAGS"] = "--offload-compress"
    os.environ["OPENASR_HIP_GPU_TARGETS"] = ";".join(arches)
    print("HIP targets", arches, flush=True)
    macros = device_macros(arches)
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
        "layout": layout,
        "device_macros": macros,
        "compression": os.environ["CXXFLAGS"],
        "bundle_version": compressed_bundles(plugin),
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
