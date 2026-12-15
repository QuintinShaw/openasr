"""Transport exact-cell qualification records as two immutable indexes.

The local signer runs after the attested build. Each detached signature
continues to bind the canonical bytes and URL of one specific cell.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import backend_catalog
import qualification_manifest as compiler


def indexed_qualifications(version: str) -> bool:
    return bool(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)) and (
        tuple(map(int, version.split("."))) >= (0, 2, 2)
    )


def _cells() -> list[tuple[str, str]]:
    matrix = Path(__file__).with_name("release_binaries_matrix.json")
    return sorted(compiler.expected_artifact_cells(json.loads(matrix.read_bytes())))


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key in Windows release metadata")
    return result


def _read(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError(f"unsafe or oversized metadata file {path.name}")
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError(f"expected an object in {path.name}")
    return data


def index_name(version: str, signatures: bool = False) -> str:
    suffix = ".signature" if signatures else ""
    return f"openasr-{version}-windows-qualification-index{suffix}.json"


def _members(version: str, signatures: bool) -> dict[str, str]:
    names = {}
    for provider, target in _cells():
        name = compiler.manifest_asset_name(version, provider, target)
        names[f"{provider}-{target}"] = name.removesuffix(".json") + ".signature.json" if signatures else name
    return names


def _validate(version: str, data: dict, signatures: bool) -> dict[str, bytes]:
    members = _members(version, signatures)
    if (data.keys() != {"schema_version", "release_subject", "cells"}
            or data["schema_version"] != 1 or data["release_subject"] != f"v{version}"
            or not isinstance(data["cells"], dict) or data["cells"].keys() != members.keys()):
        raise ValueError("qualification index differs from release or matrix")
    result = {}
    for cell, name in members.items():
        item = data["cells"][cell]
        if not isinstance(item, dict):
            raise ValueError(f"invalid qualification record for {cell}")
        provider, target = cell.split("-", 1)
        if signatures:
            manifest = compiler.manifest_asset_name(version, provider, target)
            if item.get("manifest_url") != f"https://dl.openasr.org/core/v{version}/{manifest}":
                raise ValueError(f"wrong qualification signature identity for {cell}")
        elif (item.get("release_subject") != f"v{version}"
              or item.get("schema_version") != compiler.SCHEMA_VERSION
              or item.get("provider_target") != {"provider": provider, "target": target}):
            raise ValueError(f"wrong qualification manifest identity for {cell}")
        result[name] = backend_catalog.json_bytes(item)
    return result


def write_index(root: Path, version: str, signatures: bool = False) -> Path:
    members = _members(version, signatures)
    actual = {p.name for p in root.glob(f"openasr-{version}-qualification-*.json")
              if p.name.endswith(".signature.json") == signatures}
    if actual != set(members.values()):
        raise ValueError("qualification files differ from the exact release cells")
    data = {"schema_version": 1, "release_subject": f"v{version}",
            "cells": {cell: _read(root / name) for cell, name in members.items()}}
    for name, raw in _validate(version, data, signatures).items():
        if raw != (root / name).read_bytes():
            raise ValueError(f"noncanonical qualification member {name}")
    out = root / index_name(version, signatures)
    backend_catalog._write_utf8_lf(out, data)
    return out


def unpack_index(root: Path, version: str, signatures: bool = False) -> None:
    data = _read(root / index_name(version, signatures))
    members = _validate(version, data, signatures)
    for name, raw in members.items():
        if signatures:
            manifest = root / name.replace(".signature.json", ".json")
            expected = json.loads(raw).get("manifest_sha256")
            if backend_catalog.sha256_size(manifest)[0] != expected:
                raise ValueError(f"signature does not bind {manifest.name}")
    for name, raw in members.items():
        with (root / name).open("xb") as output:
            output.write(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["manifests", "signatures", "unpack"])
    parser.add_argument("root", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    if not indexed_qualifications(args.version):
        parser.error("indexed metadata requires Core 0.2.2 or later")
    if args.action == "unpack":
        unpack_index(args.root, args.version)
        unpack_index(args.root, args.version, signatures=True)
    else:
        print(write_index(args.root, args.version, signatures=args.action == "signatures"))
