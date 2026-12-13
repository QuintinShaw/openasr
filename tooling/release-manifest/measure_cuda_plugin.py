"""Measure a same-run CUDA object handoff. Never install or publish a backend."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path("crates/openasr-core/third_party/openasr-ggml")
BUILD = Path("probe-shared")
PARTS = (
    (
        "acc.cu.obj",
        "diag.cu.obj",
        "fattn-mma-f16-instance-f16-f16-ncols1_2-ncols2_32.cu.obj",
    ),
    ("roll.cu.obj", "fill.cu.obj", "mmf-instance-ncols_8.cu.obj"),
)
ENV = os.environ


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def lines(*args):
    return subprocess.check_output(args, text=True).splitlines()


def ninja(*args):
    return lines("ninja", "-C", BUILD, *args)


def configure():
    compiler = shutil.which("nvcc")
    host = shutil.which("cl")
    require(compiler and host, "missing CUDA compiler or host compiler")
    require(
        not ENV.get("NVCC_PREPEND_FLAGS") and not ENV.get("NVCC_APPEND_FLAGS"),
        "unexpected flags",
    )
    targets = ["75-real", "80-real", "90-real", "120-real"]
    subprocess.run(
        [
            "cmake",
            "-S",
            ROOT,
            "-B",
            BUILD,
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
        ],
        check=True,
    )


def graph():
    compile_edges = [
        line.split(": ", 1)[0]
        for line in ninja("-t", "targets", "all")
        if line.split(": ", 1)[0].endswith(".cu.obj")
    ]
    outputs = {Path(s).name: s for s in compile_edges}
    require(len(outputs) == len(compile_edges) == 154, "unexpected CUDA unit set")
    sources = PARTS[0] + PARTS[1]
    require(
        len(sources) == len(set(sources)) and set(sources) <= outputs.keys(),
        "bad partition",
    )
    for key, p in outputs.items():
        require(
            not Path(p).is_absolute()
            and ".." not in Path(p).parts
            and key.endswith(".cu.obj"),
            "non-local object",
        )
    return outputs


def inputs():
    nvcc = lines("nvcc", "--version")
    require("V12.8.93" in "\n".join(nvcc), "unexpected toolkit")
    revision = lines("git", "-C", ROOT, "rev-parse", "HEAD")[0]
    require(revision == "5222d62955dc27290f6bbee8439cb7231b053df1", "unknown ggml")
    require(
        not lines("git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"),
        "modified ggml",
    )
    per_cuda = ninja("-t", "commands", "-s", *sorted(graph().values()))
    require(
        len(per_cuda) == 154, f"expected 154 compiler commands, got {len(per_cuda)}"
    )
    return dict(
        sha=ENV["GITHUB_SHA"],
        run=ENV["GITHUB_RUN_ID"],
        attempt=ENV["GITHUB_RUN_ATTEMPT"],
        ggml=revision,
        compiler=nvcc,
        sdk=ENV["WindowsSDKVersion"],
        image=ENV["ImageVersion"],
        msvc=ENV["VCToolsVersion"],
        ninja=lines("ninja", "--version"),
        cmake=lines("cmake", "--version")[0],
        compile_commands=digest("\n".join(per_cuda).encode()),
    )


def inspect(path):
    data = path.read_bytes()
    require(data[:2] in (b"\x64\x86", b"\0\0"), "not an x64 COFF object")
    magic = b"\x50\xed\x55\xba\x01\0\x10\0"
    require(data.count(magic) == 1, "expected one fat binary")
    start = data.index(magic)
    end = start + 16 + int.from_bytes(data[start + 8 : start + 16], "little")
    require(end <= len(data), "truncated fat binary")
    pos = start + 16
    arches = []
    while pos < end:
        require(pos + 64 <= end and data[pos : pos + 2] == b"\2\0", "non-native code")
        arches.append(int.from_bytes(data[pos + 28 : pos + 32], "little"))
        size = int.from_bytes(data[pos + 8 : pos + 16], "little")
        header = int.from_bytes(data[pos + 4 : pos + 8], "little")
        require(64 <= header <= 256 and size > 0, "invalid record")
        pos += header + size
    require(pos == end and sorted(arches) == [75, 80, 90, 120], "wrong device programs")
    return dict(
        size=len(data),
        sha256=digest(data),
        fatbin=digest(data[start:end]),
        device_bytes=end - start,
    )


def compile_part(side):
    begin = time.monotonic()
    configure()
    outputs = graph()
    contract = inputs()
    chosen = PARTS[side]
    start = time.monotonic()
    subprocess.run(
        ["ninja", "-C", BUILD, "-j", "4", *(outputs[name] for name in chosen)],
        check=True,
    )
    stop = time.monotonic()
    out = Path("donor" if side == 0 else "local")
    out.mkdir()
    entries = {}
    for row in (BUILD / ".ninja_log").read_text(encoding="utf-8").splitlines():
        if not row.startswith("#"):
            a, b, _, key, _ = row.split("\t")
            if key.endswith(".cu.obj"):
                name = Path(key).name
                require(name in chosen and name not in entries, "unexpected compile")
                src = BUILD / outputs[name]
                entries[name] = dict(**inspect(src), start=int(a), end=int(b))
                if side == 0:
                    shutil.copyfile(src, out / name)
    require(entries.keys() == set(chosen), "missing compile")
    write(
        out / "result.json",
        dict(
            contract=contract,
            side=side,
            entries=entries,
            compile_s=stop - start,
            setup_s=start - begin,
            cpus=os.cpu_count(),
        ),
    )
    print("Compiled", len(entries), "objects", stop - start)


def validate(record, side, contract, base, outputs):
    require(
        record["side"] == side and record["contract"] == contract, "incompatible build"
    )
    require(record["entries"].keys() == set(PARTS[side]), "object set mismatch")
    for name, row in record["entries"].items():
        path = base / (name if side == 0 else outputs[name])
        require(not path.is_symlink() and path.is_file(), "missing object")
        for key, val in inspect(path).items():
            require(val == row[key], f"{name} {key} mismatch")


def join():
    begin = time.monotonic()
    outputs = graph()
    contract = inputs()
    folder = Path("incoming")
    require(
        {f.name for f in folder.iterdir()} == set(PARTS[0]) | {"result.json"},
        "unexpected artifact content",
    )
    donor = read(folder / "result.json")
    local = read(Path("local/result.json"))
    validate(donor, 0, contract, folder, outputs)
    validate(local, 1, contract, BUILD, outputs)
    for name in PARTS[0]:
        dest = BUILD / outputs[name]
        dest.parent.mkdir(exist_ok=True, parents=True)
        require(not dest.exists(), "would overwrite an object")
        shutil.copyfile(folder / name, dest)
    objects = [BUILD / outputs[name] for name in PARTS[0] + PARTS[1]]
    report = Path("report")
    report.mkdir()
    lib = Path("transfer.lib")
    subprocess.run(["lib.exe", "/nologo", "/out:" + str(lib), *objects], check=True)
    members = lines("lib.exe", "/nologo", "/list", lib)
    require(
        sorted(Path(s).name for s in members if s.strip())
        == sorted(p.name for p in objects),
        "bad library index",
    )
    archive = lib.read_bytes()
    for p in objects:
        require(archive.count(p.read_bytes()) == 1, "changed archive member")
        shutil.copyfile(p, report / p.name)
    write(
        report / "result.json",
        dict(
            donor=donor,
            local=local,
            join_s=time.monotonic() - begin,
            archive_bytes=len(archive),
            archive_sha256=digest(archive),
            members=members,
        ),
    )
    print("Verified transfer and COFF archive for", len(objects), "objects")


if __name__ == "__main__":
    if sys.argv[1:] == ["join"]:
        join()
    elif sys.argv[1:] in (["0"], ["1"]):
        compile_part(int(sys.argv[1]))
    else:
        raise ValueError("unknown step")
