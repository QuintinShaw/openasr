#!/usr/bin/env python3
"""Generate an unsigned, offline, isolated Windows CUDA candidate catalog."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
import sys
import tomllib

import backend_catalog as backend
import qualification_manifest as qualification

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tooling/publish-model/scripts"))
from check_catalog_consistency import GateFailure, check_manifest_binding

CATALOG_URL = "https://candidate.openasr.invalid/v1/catalog.json"
ARTIFACT_URL = "https://candidate.openasr.invalid/artifacts"


def validate_abi(abi: dict) -> None:
    qualification._validate_host_abi(abi)
    flags = hashlib.sha256(b"build_shared_libs=1\nggml_backend_dl=1\nverified_backend_loading_only=1\nposition_independent_code=1\nopenasr_backend_abi_export=1\n").hexdigest()
    if abi["compile_flags_sha256"] != flags:
        raise ValueError("host ABI is not a verified-only shared backend host")
    schema = abi["schema_version"]
    legacy = (f"ggml_revision={abi['ggml_revision']}\nggml_headers_sha256={abi['ggml_headers_sha256']}\n"
              if schema == 3 else "")
    contract = (f"schema={schema}\nactivation_policy=local-trial-v2-rescue\ntarget={abi['target']}\n"
        f"crt={abi['crt']}\ntoolchain={abi['toolchain']}\ncompile_flags_sha256={flags}\n"
        f"backend_dl=1\nshared=1\nbackend_api_version={abi['ggml_backend_api_version']}\n"
        f"{legacy}openasr_ffi_sha256={abi['openasr_ffi_sha256']}\nopenasr_extension_sha256={abi['openasr_extension_sha256']}\n")
    if schema == 4:
        contract += f"ggml_host_surface_sha256={abi['ggml_host_surface_sha256']}\n"
    if hashlib.sha256(contract.encode()).hexdigest() != abi["fingerprint"]:
        raise ValueError("host ABI fingerprint does not match its contract")


def generate(args: argparse.Namespace) -> Path:
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
    if args.version != version:
        raise ValueError("candidate version differs from Core workspace version")
    abi = backend._read_json(args.host_abi)
    validate_abi(abi)
    args.provider = "cuda"
    args.base_url = ARTIFACT_URL
    args.mirror_base_url = None
    args.backend_id = None
    args.display_name = None
    args.require_single_target = False
    args.minimum_cli_version = version
    args.minimum_driver_api = "12.8.0"
    args.vendor_extract_subdir = "vendor"
    if args.vendor_tree.is_symlink() or not args.vendor_tree.is_dir() or any(
        path.is_symlink() or not (path.is_file() or path.is_dir())
        for path in args.vendor_tree.rglob("*")
    ):
        raise ValueError("vendor tree must contain only regular files and directories")
    entries = backend.compile_shared_entries(args)
    entry = entries["backend-pack-cuda-sm_86.json"]
    if not backend.host_abi_compatible(entry["host_abi"], abi) or entry["targets"] != ["sm_86"]:
        raise ValueError("candidate does not match host ABI and exact sm_86 target")
    # This is a non-release test catalog, never the release activation policy.
    entry["activation"] = {"state": "published-inert"}
    entry["min_driver_api"] = "12.8.0"
    entry["min_cli_version"] = version
    backend.backend_entries({"backends": [entry]})
    for path in (args.plugin, args.vendor_archive):
        qualification._safe_basename(path.name, "artifact filename")
        qualification._sha256_size(path)
    if args.plugin.suffix.lower() != ".dll" or args.vendor_archive.suffix.lower() != ".zip":
        raise ValueError("candidate requires a DLL and a ZIP")
    backend.pe_image_identity(args.plugin)
    if args.plugin.read_bytes().count(abi["fingerprint"].encode("ascii")) != 1:
        raise ValueError("plugin must contain the host ABI fingerprint exactly once")
    with args.plugin.open("rb") as handle:
        header = handle.read(64)
        handle.seek(struct.unpack_from("<I", header, 0x3c)[0])
        coff = handle.read(24)
    if len(coff) != 24 or struct.unpack_from("<H", coff, 4)[0] != 0x8664 or not (struct.unpack_from("<H", coff, 22)[0] & 0x2000):
        raise ValueError("plugin must be an x86_64 PE DLL")
    archive = qualification.inspect_zip(args.vendor_archive)
    archive_record = entry["files"][1]
    if archive.digest("vendor") != archive_record["extracted_tree_sha256"]:
        raise ValueError("vendor ZIP does not match vendor tree")
    names = {row[0] for row in archive.rows}
    if names != {"cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"}:
        raise ValueError("vendor ZIP must contain exactly the three root CUDA 12 runtime DLLs")
    for file, path in zip(entry["files"], (args.plugin, args.vendor_archive), strict=True):
        if (file["sha256"], file["size_bytes"]) != backend.sha256_size(path) or file["size_bytes"] <= 0:
            raise ValueError("candidate asset bytes changed")
        if file["url"] != f"{ARTIFACT_URL}/{path.name}" or file["mirrors"] != []:
            raise ValueError("candidate asset URL is not isolated")
    registry = ROOT / "model-registry"
    public = registry / "catalog.public.json"
    public_bytes = public.read_bytes()
    check_manifest_binding(label="public catalog", catalog_path=public,
                           manifest_path=registry / "catalog.public.signature.json", allow_dev_key=False)
    if public.read_bytes() != public_bytes:
        raise ValueError("public catalog changed during verification")
    catalog = json.loads(public_bytes)
    catalog["catalog_url"] = CATALOG_URL
    catalog["backends"] = [entry]
    catalog.pop("execution_approvals", None)
    output = args.output_directory.resolve()
    if output.is_relative_to(ROOT.resolve()):
        raise ValueError("output directory must be outside the repository")
    for path in (args.host_abi, args.build_manifest, args.plugin, args.vendor_archive, args.vendor_tree):
        if path.resolve().is_relative_to(output):
            raise ValueError("output directory must not contain inputs")
    output.mkdir()
    destination = output / "catalog.json"
    with destination.open("xb") as handle:
        handle.write(backend.json_bytes(catalog))
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build-manifest", "host-abi", "plugin", "vendor-archive", "vendor-tree", "output-directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    try:
        print(generate(args))
    except (ValueError, OSError, GateFailure, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
