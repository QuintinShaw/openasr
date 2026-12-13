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
    if layout == "adaptive":
        gfx11 = sorted(a for a in arches if a.startswith(("gfx110", "gfx115")))
        if len(gfx11) != 8:
            raise ValueError("unexpected GFX11 matrix")
        return generic + gfx11
    if layout in ("rdna2plain", "rdna2once"):
        return generic[:1]
    early = sorted(arch for arch in arches if arch.startswith("gfx103"))
    if early != ["gfx1030", "gfx1031", "gfx1032", "gfx1035"]:
        raise ValueError("unexpected RDNA2 targets")
    if layout in ("rdna2a", "rdna2b", "rdna2pair"):
        return {"rdna2a": early[:1], "rdna2b": early[1:2], "rdna2pair": early[:2]}[
            layout
        ]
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


def bundle_digests(path: Path) -> list[str]:
    # Map a compiler-produced COFF section to the linked PE without executing it.
    data = path.read_bytes()
    hashes = []
    index = 0
    while (index := data.find(b"CCOB", index)) >= 0:
        ver = int.from_bytes(data[index + 4 : index + 6], "little")
        codec = int.from_bytes(data[index + 6 : index + 8], "little")
        if ver in (2, 3) and codec in (0, 1):
            width = 4 if ver == 2 else 8
            n = int.from_bytes(data[index + 8 : index + 8 + width], "little")
            if 16 + 2 * width < n <= len(data) - index:
                hashes.append(hashlib.sha256(data[index : index + n]).hexdigest())
                index += n
                continue
        index += 4
    return hashes


def native_logs(release: Path) -> list[Path]:
    # Cargo may separate the package name and fingerprint into two path components.
    return [
        p
        for p in (release / "build").rglob(".ninja_log")
        if p.parent.name == "openasr-ggml-build" and p.parent.parent.name == "out"
    ]


def profile(release: Path) -> dict:
    (log,) = native_logs(release)
    phases = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        start, end, _, item, _ = line.split("\t")
        out = log.parent / item
        rel = item.replace("\\", "/")
        if not rel.endswith((".cu.obj", ".cu.o")):
            continue
        phases.append(
            {
                "file": out.name,
                "start_ms": int(start),
                "end_ms": int(end),
                "size": out.stat().st_size,
                "bundles": bundle_digests(out),
            }
        )
    print(
        len(phases),
        "CUDA source files",
        sum(len(row["bundles"]) for row in phases),
        "offload bundles",
    )
    return {
        "tasks": phases,
        "ninja_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
    }


def generic_flags(layout: str, macros: dict[str, list[str]]) -> str:
    if layout not in ("rdna2once", "adaptive"):
        return ""
    if "#define __gfx10_3_generic__ 1" not in macros["gfx10-3-generic"]:
        raise ValueError("unsupported generic compiler macro")
    # ggml currently recognizes RDNA2 by individual processor macros only.
    header = Path("target/rdna2.h").resolve()
    header.write_text(
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx10_3_generic__)\n#define RDNA2 1\n#endif\n",
        encoding="ascii",
    )
    if " " in str(header):
        raise ValueError("unsupported path with spaces")
    return " -include" + header.as_posix()


def compile_targets(arches: list[str], name: str) -> list[str]:
    # These kernels or their host dispatch distinguish RDNA 3 and 3.5. Never
    # depend on loader precedence between a generic and a specific code object.
    separate = name.startswith("mmq") or name in {
        "mmvq.cu",
        "mmf.cu",
        "ggml-cuda.cu",
        "fusion.cu",
        "gated-delta-net-mma.cu",
    }
    if separate:
        return [a for a in arches if a != "gfx11-generic"]
    return [a for a in arches if a.endswith("-generic")]


def launch(args: list[str]) -> int:
    units = [Path(x).name for x in args if x.lower().endswith(".cu")]
    if not units:
        return subprocess.run(args).returncode
    (unit,) = units
    arches = targets("adaptive")
    used = compile_targets(arches, unit)
    drop = [a for a in arches if a not in used]
    base = Path(os.environ["MEASURE_HIP_RECORDS"])
    with (base / (unit + ".json")).open("x", encoding="utf-8") as out:
        json.dump({"source": unit, "targets": used}, out)
    return subprocess.run([*args, *("--no-offload-arch=" + a for a in drop)]).returncode


def verify_profiles(layout: str, release: Path, plugin: Path) -> dict:
    result = profile(release)
    if layout != "adaptive":
        return result
    units = Path(os.environ["MEASURE_HIP_RECORDS"])
    enabled = [json.loads(p.read_bytes()) for p in sorted(units.glob("*.cu.json"))]
    if len(enabled) != 154 or not any(len(r["targets"]) == 10 for r in enabled):
        raise ValueError(f"per-file compiler launcher missing: {len(enabled)}")
    images = bundle_digests(plugin)
    recorded = [x for row in result["tasks"] for x in row["bundles"]]
    if sorted(images) != sorted(recorded) or len(images) != 145:
        raise ValueError("device objects do not map to the 145 linked bundles")
    result["translation_units"] = enabled
    print(
        "Architecture lists applied before code generation",
        len(enabled),
        sum(len(x["targets"]) for x in enabled),
    )
    return result


def main() -> None:
    layout = sys.argv[1]
    arches = targets(layout)
    if os.environ.get("CXXFLAGS"):
        raise ValueError("unexpected external C++ compiler flags")
    os.environ["CXXFLAGS"] = "--offload-compress"
    os.environ["OPENASR_HIP_GPU_TARGETS"] = ";".join(arches)
    print("HIP targets", arches, flush=True)
    macros = device_macros(arches)
    os.environ["CXXFLAGS"] += generic_flags(layout, macros)
    os.environ["CMAKE_EXPORT_COMPILE_COMMANDS"] = "ON"
    if layout == "adaptive":
        records = Path("target/translation-units").resolve()
        records.mkdir()
        os.environ["MEASURE_HIP_RECORDS"] = str(records)
        os.environ["CMAKE_CXX_COMPILER_LAUNCHER"] = ";".join(
            [
                Path(sys.executable).as_posix(),
                Path(__file__).resolve().as_posix(),
                "--launch",
            ]
        )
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
                logs = native_logs(release)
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
        "compression": "--offload-compress",
        "rdna2_mapping": layout in ("rdna2once", "adaptive"),
        "profile": verify_profiles(layout, release, plugin),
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
    output = Path("measurement") / layout
    output.mkdir(parents=True)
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
    if sys.argv[1:2] == ["--launch"]:
        raise SystemExit(launch(sys.argv[2:]))
    main()
    Path("target").rename("cold-" + sys.argv[1])
