"""Build one Windows DLL per provider. Signing and publishing are separate steps."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
MATRIX = HERE.with_name("release_binaries_matrix.json")
GGML = ROOT / "crates/openasr-core/third_party/openasr-ggml"
# Pin the reviewed build surface, not the revision of unrelated local kernels.
SCREENED_SURFACE = "477137a82b212f31558981dae06e755c377ef7c5fe846b1b256ea1371d11167d"
# A new operator needs review before it can share generic device code.
HIP_SOURCES = "849600a3994cad2918a7a1b0b9aac6eb94d6d89161505c78b1e197b0eb941180"
GENERIC = ["gfx10-3-generic", "gfx11-generic", "gfx12-generic"]


def plan(provider, rows, *, cuda_control=None):
    logical = sorted(
        row[f"{provider}_gpu_target"]
        for row in rows
        if not row.get("experimental") and row.get("provider") == provider
        and row.get("distribution") == "plugin"
    )
    if provider == "cuda":
        if logical != sorted(["75", "80", "86", "89", "90", "120"]):
            raise ValueError("review the CUDA target matrix")
        if cuda_control is not None:
            if cuda_control not in logical:
                raise ValueError("expected one CUDA target from the plugin matrix")
            return [cuda_control + "-real"]
        # sm_80 also serves sm_86 and sm_89. Use native images only.
        return ["75-real", "80-real", "90-real", "120-real"]
    if cuda_control is not None:
        raise ValueError("a CUDA control requires the cuda provider")
    gfx11 = [f"gfx{prefix}{i}" for prefix in (110, 115) for i in range(4)]
    if provider != "hip" or logical != [
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1035",
        *gfx11,
        "gfx1200",
        "gfx1201",
    ]:
        raise ValueError("review the HIP target matrix")
    return GENERIC + gfx11


def build_targets(provider, arches):
    return ["sm_" + arch for arch in arches] if provider == "cuda" else arches


def shared_row(provider, rows):
    """Collapse reviewed logical cells only. Diagnostic rows remain addressable."""
    plan(provider, rows)
    cells = [r for r in rows if r.get("provider") == provider
             and r.get("distribution") == "plugin" and not r.get("experimental")]
    varying = {"asset", "target", f"{provider}_gpu_target", "vendor_owner",
               "cuda_toolkit", "min_driver_api"}
    common = [{k: v for k, v in row.items() if k not in varying} for row in cells]
    if any(row != common[0] for row in common):
        raise ValueError(f"review divergent {provider} build settings")
    prefix = "rocm" if provider == "hip" else provider
    row = dict(common[0], shared_plugin=True, vendor_owner=True,
               target=f"x86_64-pc-windows-msvc-{provider}-shared-plugin",
               asset=f"windows-x86_64-{prefix}-shared-plugin")
    if provider == "cuda":
        # Use the toolkit that supports the newest native image. Minimum
        # driver requirements remain part of each logical catalog entry.
        row["cuda_toolkit"] = "12.8.1"
    return row


def hip_targets(name, arches):
    # These kernels or their host dispatch distinguish RDNA 3 from 3.5.
    # Never rely on loader precedence between generic and specific code.
    if name.startswith("mmq") or name in {
        "mm.cu",  # Matmul dispatch moved out of ggml-cuda.cu.
        "mmvq.cu",
        "mmf.cu",
        "ggml-cuda.cu",
        "fusion.cu",
        "gated-delta-net-mma.cu",
    }:
        return [arch for arch in arches if arch != "gfx11-generic"]
    return GENERIC


def screened_sources():
    # The pinned CMake build uses only these five vector instantiations.
    root = GGML / "src/ggml-cuda"
    vec = {
        f"fattn-vec-instance-{t}-{t}.cu"
        for t in ("q4_0", "q8_0", "bf16", "f16", "f8_e4m3")
    }
    sources = [*root.glob("*.cu"), *(root / "template-instances").glob("*.cu")]
    names = sorted(
        p.name for p in sources if not p.name.startswith("fattn-vec-") or p.name in vec
    )
    if hashlib.sha256("\n".join(names).encode()).hexdigest() != HIP_SOURCES:
        raise ValueError("review the HIP source list")
    return names


def launch(args):
    units = [Path(x).name for x in args if x.lower().endswith(".cu")]
    if units:
        (name,) = units
        if name not in screened_sources():
            raise ValueError(f"unreviewed HIP source: {name}")
        arches = os.environ["OPENASR_HIP_GPU_TARGETS"].split(";")
        used = hip_targets(name, arches)
        args = [*args, *("--no-offload-arch=" + a for a in arches if a not in used)]
        record = Path(os.environ["OPENASR_HIP_RECORDS"]) / (name + ".json")
        with record.open("x", encoding="utf-8") as out:
            json.dump(used, out)
    return subprocess.run(args).returncode


def verify_units(records, arches):
    names = sorted(path.stem for path in records.glob("*.cu.json"))
    if names != screened_sources():
        raise ValueError("incomplete HIP compiler launcher records")
    for name in names:
        used = json.loads((records / (name + ".json")).read_bytes())
        if used != hip_targets(name, arches):
            raise ValueError(f"unexpected device targets for {name}")


def hip_flags(out, env):
    compiler = Path(env["HIP_PATH"]) / "bin/clang.exe"
    screened_sources()
    print(subprocess.check_output([str(compiler), "--version"], text=True), flush=True)
    shader = out / "arch_probe.hip"
    shader.write_text("// Print target predefines only.\n", encoding="ascii")
    macros = subprocess.check_output(
        [
            str(compiler),
            "-x",
            "hip",
            "-nogpuinc",
            "-nogpulib",
            "--offload-device-only",
            "--offload-arch=gfx10-3-generic",
            "-E",
            "-dM",
            str(shader),
        ],
        text=True,
    ).splitlines()
    if not {
        "#define __gfx10_3_generic__ 1",
        "#define __HIP_DEVICE_COMPILE__ 1",
    }.issubset(macros):
        raise ValueError("unsupported HIP compiler")
    # This ggml version recognizes RDNA2 only by its individual processor macros.
    header = out / "rdna2.h"
    header.write_text(
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx10_3_generic__)\n"
        "#define RDNA2 1\n#endif\n",
        encoding="ascii",
    )
    records = out / "translation-units"
    records.mkdir()
    env.update(
        CXXFLAGS="--offload-compress -include" + header.as_posix(),
        CMAKE_EXPORT_COMPILE_COMMANDS="ON",
        CMAKE_CXX_COMPILER_LAUNCHER=";".join(
            (Path(sys.executable).as_posix(), HERE.as_posix(), "--launch")
        ),
        OPENASR_HIP_RECORDS=str(records),
    )


def verify_pack(pack, provider, arches):
    data = json.loads((pack / "openasr-backend-build-v1.json").read_bytes())
    expected = build_targets(provider, arches)
    if (
        data.get("host_abi", {}).get("schema_version") != 4
        or data["host_abi"].get("ggml_host_surface_sha256") != SCREENED_SURFACE
        or data["target"] != "x86_64-pc-windows-msvc"
        or data["topology"] != "neutral-backend-dl"
        or not data["providers"][provider]
        or data["backend_targets"][provider] != expected
    ):
        raise ValueError("plugin build manifest differs from the requested layout")
    dll = pack / f"ggml-{provider}.dll"
    with dll.open("rb") as src:
        if src.read(2) != b"MZ":
            raise ValueError("expected a Windows DLL")
        src.seek(0)
        return hashlib.file_digest(src, "sha256").hexdigest()


def build(provider, arches, out):
    if sys.platform != "win32" or " " in str(out) or ";" in str(out):
        raise ValueError("use a fresh Windows build path without spaces or semicolons")
    if not (GGML / ".git").exists():
        raise ValueError("use a clean ggml checkout")
    if subprocess.check_output(
        ["git", "-C", str(GGML), "status", "--porcelain", "--ignored", "--", "src"]
    ):
        raise ValueError("use clean ggml sources")
    subprocess.run(["git", "-C", str(GGML), "diff", "--exit-code", "HEAD"], check=True)
    if ";" in str(HERE) or ";" in sys.executable:
        raise ValueError("CMake launcher paths cannot contain semicolons")
    env = os.environ.copy()
    for name in (
        "CXXFLAGS",
        "CMAKE_CXX_COMPILER_LAUNCHER",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
    ):
        if env.get(name):
            raise ValueError(f"unexpected compiler override: {name}")
    out.mkdir(parents=True)
    env.update(
        CARGO_TARGET_DIR=str(out),
        OPENASR_GGML_NATIVE="0",
        OPENASR_EXPECTED_GGML_HOST_SURFACE_SHA256=SCREENED_SURFACE,
        OPENASR_BACKEND_TOOLCHAIN_CONTRACT="msvc-v143",
    )
    env[f"OPENASR_{provider.upper()}_GPU_TARGETS"] = ";".join(arches)
    if provider == "hip":
        hip_flags(out, env)
    else:
        # Use the exact root consumed by build.rs, even on multi-SDK machines.
        nvcc = Path(env["CUDA_PATH"]) / "bin/nvcc.exe"
        if "V12.8.93" not in subprocess.check_output(
            [str(nvcc), "--version"], text=True
        ):
            raise ValueError("expected CUDA 12.8.1")
        env["NVCC_PREPEND_FLAGS"] = "--compress-mode=size"
    subprocess.run(
        [
            "cargo",
            "build",
            "--target",
            "x86_64-pc-windows-msvc",
            "--locked",
            "--release",
            "-p",
            "openasr-plugin-build",
            "--features",
            "release-plugin," + provider,
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    if provider == "hip":
        verify_units(out / "translation-units", arches)
    pack = out / "x86_64-pc-windows-msvc/release/openasr-backend-packs" / provider
    digest = verify_pack(pack, provider, arches)
    print(f"Verified plugin layout: {pack}  sha256={digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=["cuda", "hip"])
    parser.add_argument(
        "--build",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="compile the plan in a fresh directory (default: print only)",
    )
    parser.add_argument(
        "--cuda-control",
        metavar="SM",
        help="build a single native CUDA target (e.g. 86) for comparison",
    )
    args = parser.parse_args()
    try:
        arches = plan(
            args.provider, json.loads(MATRIX.read_bytes()), cuda_control=args.cuda_control
        )
    except ValueError as error:
        parser.error(str(error))
    print(args.provider, ";".join(arches), flush=True)
    if args.build:
        build(args.provider, arches, args.build.resolve())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--launch"]:
        sys.exit(launch(sys.argv[2:]))
    main()
