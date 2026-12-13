"""Measure a same-run CUDA object handoff. Never install or publish a backend."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path("crates/openasr-core/third_party/openasr-ggml")
# Measured longest-first assignments. Indices are tied to a digest of the sorted target names.
ORDER = tuple(
    tuple(map(int, p.split()))
    for p in (
        "106 25 117 33 113 36 26 104 47 39 32 38 27 99 110 114 112 102 103 34 111 62 59 44 51 60 61 68 49 29 46 83 30 57 81 80 7 90 89 86 148 78 69 20 67 133 15 48 142 141 131 16 95 19 14 73 145 65 0 21 149 3 152 64 9 129 4 94 56 150 127 138 11 125 8 124 137",
        "40 105 31 116 109 37 120 5 42 118 45 121 41 98 28 115 101 43 97 100 107 108 50 52 23 55 54 96 53 24 75 84 85 58 82 35 93 79 92 91 88 87 70 143 123 140 144 66 18 77 151 147 135 71 119 153 10 13 146 12 1 2 22 72 6 76 74 134 130 63 128 122 126 136 132 17 139",
    )
)
CACHE_KEYS = {
    "BUILD_SHARED_LIBS": "ON",
    "CMAKE_BUILD_TYPE": "Release",
    "CMAKE_CUDA_ARCHITECTURES": "75-real;80-real;90-real;120-real",
    "CMAKE_GENERATOR": "Ninja",
    "CMAKE_GENERATOR_PLATFORM": "",
    "CMAKE_GENERATOR_TOOLSET": "",
    "GGML_BACKEND_DL": "ON",
    "GGML_CPU_ALL_VARIANTS": "ON",
    "GGML_CUDA": "ON",
    "GGML_CUDA_GRAPHS": "OFF",
    "GGML_HIP": "OFF",
    "GGML_NATIVE": "OFF",
    "GGML_OPENMP": "ON",
    "GGML_SYCL": "OFF",
    "GGML_VULKAN": "OFF",
    "OPENASR_VERIFIED_BACKEND_LOADING_ONLY": "ON",
}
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


def wait(label):
    name = ENV[label]
    url = f"repos/{ENV['GITHUB_REPOSITORY']}/actions/runs/{ENV['GITHUB_RUN_ID']}/artifacts?name={name}"
    end = time.monotonic() + (300 if label == "PREFLIGHT" else 1440)
    while time.monotonic() < end:
        info = json.loads(subprocess.check_output(["gh", "api", url], timeout=30))
        if info["total_count"]:
            (item,) = info["artifacts"]
            require(
                info["total_count"] == 1
                and not item["expired"]
                and item["name"] == name
                and item["workflow_run"]["head_sha"] == ENV["GITHUB_SHA"],
                "artifact provenance mismatch",
            )
            print("Handoff", item["id"], item["digest"], item["size_in_bytes"], "bytes")
            return
        time.sleep(8)
    raise TimeoutError(name)


def configure():
    # CI-only configure stop. Retain the repository's CMake flags and derived ABI.
    require(
        ENV["GITHUB_ACTIONS"] == "true"
        and ENV["GITHUB_REF"] == "refs/heads/experiment/windows-cuda-fat-dll",
        "unexpected checkout",
    )
    script = Path("crates/openasr-core/build.rs")
    original = script.read_bytes()
    require(
        digest(original.replace(b"\r\n", b"\n"))
        == "418e7dfe6b5515a69a8bbb4537696db715c0c3c22a0d56f20402b0a4013dde0e",
        "unexpected build entry point",
    )
    anchor = b"    run(&mut configure);"
    require(original.count(anchor) == 1, "ambiguous configure")
    stop = b"""
    if env::var_os("OPENASR_MEASURE_CONFIGURE_ONLY").is_some() {
        fs::write(build_dir.join("observed-abi.json"), backend_host_abi_json.to_string()).unwrap();
        return;
    }
"""
    try:
        script.write_bytes(original.replace(anchor, anchor + stop))
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "-p",
                "openasr-plugin-build",
                "--features",
                "release-plugin,cuda",
            ],
            check=True,
            env=dict(
                ENV,
                OPENASR_MEASURE_CONFIGURE_ONLY="1",
                OPENASR_CUDA_GPU_TARGETS="75-real;80-real;90-real;120-real",
            ),
        )
    finally:
        script.write_bytes(original)
    require(not lines("git", "diff", "--name-only"), "workspace changed")


def locate():
    (build,) = [
        p.parent
        for p in Path("target/release/build").rglob("observed-abi.json")
        if p.parent.name == "openasr-ggml-build"
    ]
    return build


def partition(outputs):
    ordered = sorted(outputs)
    require(
        digest("\n".join(ordered).encode())
        == "7c2f18936eb926651a5649bb20dc7617a9b41ab2b345727b0a6786b21f77f2b7",
        "unmeasured source set",
    )
    require(sorted(ORDER[0] + ORDER[1]) == list(range(154)), "invalid partition")
    return tuple(tuple(ordered[i] for i in part) for part in ORDER)


def external_objects(source, outputs):
    # Leave the original Ninja graph untouched. Only the already compiled object
    # edges become inputs in the throwaway link graph.
    keep = []
    removed = set()
    skip = False
    for line in source.splitlines(keepends=True):
        if skip and line.startswith((" ", "\t")):
            continue
        skip = False
        if line.startswith("build "):
            dst, _, rule = line[6:].partition(": ")
            if dst.endswith(".cu.obj"):
                key = Path(dst).name
                require(
                    rule.startswith("CUDA_COMPILER")
                    and key in outputs
                    and Path(outputs[key]) == Path(dst)
                    and key not in removed
                    and not line.rstrip().endswith("$"),
                    "unknown compile edge",
                )
                removed.add(key)
                skip = True
                continue
        keep.append(line)
    require(removed == outputs.keys(), "unexpected compiler graph")
    return "".join(keep)


def check_link_plan(outputs):
    source = (BUILD / "build.ninja").read_text(encoding="utf-8")
    joined = external_objects(source, outputs)
    dest = BUILD / "handoff.ninja"
    dest.write_text(joined, encoding="utf-8", newline="\n")
    all_cmds = Counter(ninja("-t", "commands", "ggml"))
    cuda_cmds = Counter(ninja("-t", "commands", "-s", *sorted(outputs.values())))
    rest = Counter(ninja("-f", "handoff.ninja", "-t", "commands", "ggml"))
    require(
        len(cuda_cmds) == 154 and not cuda_cmds & rest and all_cmds == cuda_cmds + rest,
        "unexpected change outside CUDA compiles",
    )
    require(
        sum(
            n
            for c, n in rest.items()
            if "ggml-cuda.dll" in c.lower()
            and (
                "link.exe" in c.lower()
                or "vs_link_dll" in c.lower()
                or "nvcc" in c.lower()
            )
        )
        == 1,
        "expected one CUDA DLL link",
    )
    return dict(
        compile=len(cuda_cmds), remaining=rest.total(), graph=digest(joined.encode())
    )


def graph():
    compile_edges = [
        line.split(": ", 1)[0]
        for line in ninja("-t", "targets", "all")
        if line.split(": ", 1)[0].endswith(".cu.obj")
    ]
    outputs = {Path(s).name: s for s in compile_edges}
    require(len(outputs) == len(compile_edges) == 154, "unexpected CUDA unit set")
    for key, p in outputs.items():
        require(
            not Path(p).is_absolute()
            and ".." not in Path(p).parts
            and key.endswith(".cu.obj"),
            "non-local object",
        )
    return outputs


def tree_digest(root):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    require(files, f"missing compiler inputs under {root.name}")
    summary = hashlib.sha256()
    for p in files:
        summary.update(p.relative_to(root).as_posix().encode() + b"\0")
        with p.open("rb") as stream:
            summary.update(hashlib.file_digest(stream, "sha256").digest())
    return dict(files=len(files), sha256=summary.hexdigest())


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
    abi = read(BUILD / "observed-abi.json")
    require(
        abi["ggml_revision"] == revision
        and abi["target"] == "x86_64-pc-windows-msvc"
        and abi["toolchain"] == "msvc-v143",
        "unexpected ABI",
    )
    cache = dict(
        line.split("=", 1)
        for line in (BUILD / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.startswith(("#", "//"))
    )
    selected = {
        k.split(":", 1)[0]: v
        for k, v in cache.items()
        if k.split(":", 1)[0] in CACHE_KEYS
    }
    require(
        selected == CACHE_KEYS
        and [v for k, v in cache.items() if k.startswith("OPENASR_BACKEND_ABI_V1:")]
        == [abi["fingerprint"]],
        f"CMake options drifted {selected}",
    )
    tools = {
        k: digest(Path(shutil.which(k)).read_bytes())
        for k in ["cl.exe", "nvcc.exe", "link.exe"]
    }
    cuda = Path(shutil.which("nvcc.exe")).parent.parent
    for name in ("bin/ptxas.exe", "bin/fatbinary.exe", "nvvm/bin/cicc.exe"):
        tools[name] = digest((cuda / name).read_bytes())
    for subdir in ("include", "nvvm/libdevice", "lib/x64"):
        tools[subdir] = tree_digest(cuda / subdir)
    tools["msvc_headers"] = tree_digest(Path(ENV["VCToolsInstallDir"]) / "include")
    return dict(
        abi=abi,
        tools=tools,
        options=selected,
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
        link_commands=digest(
            "\n".join(sorted(ninja("-t", "commands", "ggml"))).encode()
        ),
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
    outputs = graph()
    contract = inputs()
    require(read(Path("ready.json")) == contract, "local compile context changed")
    require(
        check_link_plan(outputs) == read(Path("link-plan.json")), "link plan changed"
    )
    peer = read(Path("peer/ready.json"))
    require(
        peer == contract,
        f"worker mismatch in {sorted(k for k in contract if peer.get(k) != contract[k])}",
    )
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
            setup_s=read(Path("timing.json"))["setup_s"],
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


def verify_images(data, expected):
    # Compare multisets, including duplicate records. No inference from DLL size.
    seen = Counter()
    end = 0
    while True:
        start = data.find(b"\x50\xed\x55\xba\x01\0\x10\0", end)
        if start < 0:
            break
        end = start + 16 + int.from_bytes(data[start + 8 : start + 16], "little")
        require(end <= len(data), "truncated linked image")
        seen[digest(data[start:end])] += 1
    require(seen == Counter(expected) and seen.total() == 154, "device record mismatch")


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
        require(
            digest(dest.read_bytes()) == donor["entries"][name]["sha256"], "copy failed"
        )
    report = Path("report")
    report.mkdir()
    plan = check_link_plan(outputs)
    require(plan == read(Path("link-plan.json")), "link command drift")
    log = BUILD / ".ninja_log"
    past = log.read_bytes()
    start = time.monotonic()
    subprocess.run(
        ["ninja", "-C", BUILD, "-f", "handoff.ninja", "-j", "4", "ggml"], check=True
    )
    elapsed = time.monotonic() - start
    content = log.read_bytes()
    require(content.startswith(past), "build history was rewritten")
    built = [
        line.split("\t")[3]
        for line in content[len(past) :].decode().splitlines()
        if not line.startswith("#")
    ]
    require(not any(p.endswith(".cu.obj") for p in built), "unexpected CUDA rebuild")
    require(sum(Path(p).name == "ggml-cuda.dll" for p in built) == 1, "CUDA link count")
    dll = BUILD / "bin/ggml-cuda.dll"
    data = dll.read_bytes()
    require(
        data[:2] == b"MZ" and contract["abi"]["fingerprint"].encode() in data,
        "unexpected DLL",
    )
    verify_images(
        data,
        [
            entry["fatbin"]
            for part in (donor, local)
            for entry in part["entries"].values()
        ],
    )
    shutil.copyfile(dll, report / dll.name)
    write(
        report / "result.json",
        dict(
            donor=donor,
            local=local,
            plan=plan,
            extra_outputs=len(built),
            link_stage_s=elapsed,
            join_s=time.monotonic() - begin,
            dll_bytes=dll.stat().st_size,
            sha256=digest(data),
        ),
    )
    print("Checked", len(outputs), "compilations, one DLL", len(data), "bytes")


if __name__ == "__main__":
    if sys.argv[1:] in (["wait", "PREFLIGHT"], ["wait", "HANDOFF"]):
        wait(sys.argv[2])
        sys.exit(0)
    require(
        not ENV.get("NVCC_PREPEND_FLAGS") and not ENV.get("NVCC_APPEND_FLAGS"),
        "unexpected compiler flags",
    )
    ENV["NVCC_PREPEND_FLAGS"] = "--compress-mode=size"
    if sys.argv[1:] == ["configure"]:
        start = time.monotonic()
        configure()
        BUILD = locate()
        outputs = graph()
        PARTS = partition(outputs)
        contract = inputs()
        plan = check_link_plan(outputs)
        write(Path("link-plan.json"), plan)
        print(plan)
        write(Path("ready.json"), contract)
        write(Path("timing.json"), dict(setup_s=time.monotonic() - start))
    else:
        BUILD = locate()
        PARTS = partition(graph())
        if sys.argv[1:] == ["join"]:
            join()
        elif sys.argv[1:] in (["0"], ["1"]):
            compile_part(int(sys.argv[1]))
        else:
            raise ValueError("unknown step")
