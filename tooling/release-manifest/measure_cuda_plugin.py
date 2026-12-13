"""Build nine objects without linking. Reject missing kernels or unexpected target lists."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path("crates/openasr-core/third_party/openasr-ggml")
OUT = Path("measurement")
KERNELS = (
    "acc.cu",
    "mmf-instance-ncols_8.cu",
    "fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_32.cu",
)


def layouts() -> dict[str, list[str]]:
    matrix = Path(__file__).with_name("release_binaries_matrix.json")
    arches = [
        r["cuda_gpu_target"]
        for r in json.loads(matrix.read_bytes())
        if r.get("provider") == "cuda" and r["distribution"] == "plugin"
    ]
    if arches != ["75", "80", "86", "89", "90", "120"]:
        raise ValueError("unknown GPU matrix")
    families = [x for x in arches if x not in {"86", "89"}]
    return {
        "shared": [x + "-real" for x in families],
        "virtual": [x + "-virtual" for x in families],
        "exact": [x + "-real" for x in arches],
    }


def lines(*args: str) -> list[str]:
    return subprocess.check_output(args, text=True).splitlines()


def measure(kind: str, targets: list[str]) -> dict:
    build = Path("probe-" + kind)
    dest = OUT / kind
    dest.mkdir()
    compiler = shutil.which("nvcc")
    host = shutil.which("cl")
    if not compiler or not host:
        raise ValueError("missing compiler")
    cfg = [
        "cmake",
        "-S",
        str(ROOT),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CUDA_COMPILER=" + Path(compiler).as_posix(),
        "-DCMAKE_CUDA_HOST_COMPILER=" + Path(host).as_posix(),
        "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(targets),
        "-DCMAKE_CUDA_FLAGS=--compress-mode=size",
        "-DGGML_NATIVE=OFF",
        "-DGGML_CCACHE=OFF",
        "-DBUILD_SHARED_LIBS=ON",
        "-DGGML_BACKEND_DL=ON",
        "-DOPENASR_VERIFIED_BACKEND_LOADING_ONLY=ON",
        "-DGGML_BUILD_TESTS=OFF",
        "-DGGML_BUILD_EXAMPLES=OFF",
        "-DGGML_CUDA=ON",
        "-DGGML_CUDA_FA=ON",
        "-DGGML_CUDA_GRAPHS=OFF",
        "-DGGML_CUDA_NCCL=OFF",
        "-DGGML_CUDA_FORCE_MMQ=OFF",
        "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
    ]
    subprocess.run(cfg, check=True)
    all_targets = lines("ninja", "-C", str(build), "-t", "targets", "all")
    selected = []
    for name in KERNELS:
        (obj,) = [
            row.split(": ", 1)[0]
            for row in all_targets
            if row.split(": ", 1)[0].replace("\\", "/").endswith("/" + name + ".obj")
        ]
        selected.append(obj)
    t = time.monotonic()
    subprocess.run(["ninja", "-C", build, "-j", "3", *selected], check=True)
    elapsed = time.monotonic() - t
    tasks = []
    for line in (build / ".ninja_log").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        begin, end, _, obj, _ = line.split("\t")
        if obj.endswith(".cu.obj"):
            location = build / obj
            data = location.read_bytes()
            if location.name not in [k + ".obj" for k in KERNELS] or not data:
                raise ValueError("unplanned object")
            shutil.copyfile(location, dest / location.name)
            tasks.append(
                {
                    "object": location.name,
                    "elapsed_ms": int(end) - int(begin),
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    if len(tasks) != len(KERNELS):
        raise ValueError("incomplete profile")
    print(kind, targets, elapsed, tasks)
    return {"kind": kind, "targets": targets, "wall_s": elapsed, "tasks": tasks}


def main() -> None:
    nvcc = lines("nvcc", "--version")
    if "release 12.8," not in "\n".join(nvcc):
        raise ValueError("wrong toolkit")
    if os.environ.get("NVCC_PREPEND_FLAGS") or os.environ.get("NVCC_APPEND_FLAGS"):
        raise ValueError("unexpected CUDA compiler flags")
    OUT.mkdir()
    for kind, targets in layouts().items():
        facts = measure(kind, targets)
        facts.update(
            commit=os.environ["GITHUB_SHA"],
            nvcc=nvcc,
            ggml=lines("git", "-C", str(ROOT), "rev-parse", "HEAD")[0],
            cpus=os.cpu_count(),
            image=os.environ.get("ImageVersion"),
        )
        (OUT / (kind + ".json")).write_text(
            json.dumps(facts, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
