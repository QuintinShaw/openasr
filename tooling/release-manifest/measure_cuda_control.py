"""Windows-only experiment. No release, signing, installation or device activation."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import windows_shared_plugin as plugin


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def compile_probe(version, nvcc):
    required = {"12.6.3": "V12.6.85", "12.8.1": "V12.8.93"}[version]
    if required not in command(nvcc, "--version"):
        raise ValueError("unexpected CUDA compiler")
    build_dir = Path(os.environ["RUNNER_TEMP"]) / "probe"
    subprocess.run([
        "cmake", "-S", plugin.GGML, "-B", build_dir, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=OFF",
        "-DGGML_CUDA_GRAPHS=OFF", "-DGGML_NATIVE=OFF", "-DGGML_BACKEND_DL=ON",
        "-DBUILD_SHARED_LIBS=ON", "-DGGML_BUILD_TESTS=OFF", "-DGGML_BUILD_EXAMPLES=OFF",
        "-DCMAKE_CUDA_ARCHITECTURES=86-real", f"-DCMAKE_CUDA_COMPILER={nvcc.as_posix()}",
    ], check=True)
    targets = command("ninja", "-C", build_dir, "-t", "targets", "all").splitlines()
    (obj,) = [t.split(": ", 1)[0] for t in targets if t.split(": ", 1)[0].endswith("ggml-cuda.cu.obj")]
    subprocess.run(["ninja", "-C", build_dir, "-j", "2", obj], check=True)
    print("Compiled", obj, required)


def main(layout):
    nvcc = Path(os.environ["CUDA_PATH"]) / "bin/nvcc.exe"
    print(command(nvcc, "--version"))
    if layout in ("12.6.3", "12.8.1"):
        compile_probe(layout, nvcc)
        return
    groups = {
        "dedicated": ["86-real"],
        "shared": plugin.plan("cuda", json.loads(plugin.MATRIX.read_bytes())),
    }
    arches = groups[layout]
    out = Path(os.environ["RUNNER_TEMP"]) / "cuda-images"
    start = time.perf_counter()
    plugin.build("cuda", arches, out)
    seconds = time.perf_counter() - start
    pack = out / "x86_64-pc-windows-msvc/release/openasr-backend-packs/cuda"
    dest = Path("control")
    dest.mkdir()
    for name in ("ggml-cuda.dll", "openasr-backend-build-v1.json", "openasr-backend-host-abi-v1.json"):
        shutil.copyfile(pack / name, dest / name)
    result = dict(
        layout=layout, cmake_targets=arches, compile_seconds=seconds,
        sha256=plugin.verify_pack(dest, "cuda", arches),
        dll_bytes=(dest / "ggml-cuda.dll").stat().st_size, nvcc=command(nvcc, "--version"),
        nvcc_override="--compress-mode=size", commit=command("git", "rev-parse", "HEAD"),
        ggml=command("git", "-C", plugin.GGML, "rev-parse", "HEAD"),
        ggml_tree=command("git", "-C", plugin.GGML, "rev-parse", "HEAD^{tree}"),
        run=int(os.environ["GITHUB_RUN_ID"]), attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]),
        signed=False,
    )
    text = json.dumps(result, indent=2) + "\n"
    (dest / "result.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
