#!/usr/bin/env python3
"""Materialize publish result sidecars from existing .oasr packs.

This is a recovery/bridging tool for packs that already exist under
tmp/publish/<model>/packs/ but were produced before convert.sh emitted
<model>.<quant>.result.json. It is deliberately fail-closed: missing packs,
non-.oasr pack paths, invalid existing sidecars, and existing sidecars whose
contents differ from the observed pack all fail without rewriting them.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
from pathlib import Path
from typing import Iterable

from _catalog import CATALOG_CORE, QUANT_METADATA, load as load_publish_catalog
from _file_loaders import atomic_write_json, load_json, load_toml
from _pathlib_helpers import repo_root

SCRIPT_DIR = Path(__file__).resolve().parent
CATALOG = CATALOG_CORE
QWEN3_ASR_EXPECTED_GENERAL_ARCHITECTURE = b"qwen3-asr"
QWEN3_ASR_LEGACY_GENERAL_ARCHITECTURE = b"qwen3asr"
DIARIZEN_EXPECTED_GENERAL_ARCHITECTURE = b"diarizen-wavlm-conformer-segmentation"
COHERE_V2_EXPECTED_GENERAL_ARCHITECTURE = b"cohere_asr_v2"
DIARIZEN_REQUIRED_HEADER_MARKERS = (
    b"openasr.source.name",
    b"BUT-FIT/diarizen-wavlm-large-s80-md-v2",
    b"openasr.source.revision",
    b"f27b9ffbedcf422856d104ecee9b94be37ea578e",
    b"openasr.license.name",
    b"CC BY-NC 4.0",
    b"openasr.license.source",
    b"https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2/blob/f27b9ffbedcf422856d104ecee9b94be37ea578e/README.md",
)
GGUF_GENERAL_ARCHITECTURE_KEY = b"general.architecture"


class ResultSidecarError(RuntimeError):
    """Raised when a sidecar cannot be materialized safely."""


def load_catalog(path: Path) -> dict:
    if path == CATALOG:
        return load_publish_catalog()
    return load_toml(path)


def catalog_quants(catalog_path: Path, model: str) -> list[str]:
    catalog = load_catalog(catalog_path)
    try:
        quants = catalog[model].get("candidate_quants", catalog[model]["quants"])
    except KeyError as error:
        raise ResultSidecarError(f"unknown model in publish catalog: {model}") from error
    if not isinstance(quants, list) or not all(isinstance(quant, str) for quant in quants):
        raise ResultSidecarError(f"invalid quant list for model: {model}")
    return quants


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_general_architecture(model: str) -> bytes | None:
    if model.startswith("qwen3-asr-"):
        return QWEN3_ASR_EXPECTED_GENERAL_ARCHITECTURE
    if model in {"cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"}:
        return COHERE_V2_EXPECTED_GENERAL_ARCHITECTURE
    if model == "diarizen-large-s80-v2":
        return DIARIZEN_EXPECTED_GENERAL_ARCHITECTURE
    return None


def validate_pack_runtime_metadata(model: str, pack: Path) -> None:
    expected = expected_general_architecture(model)
    if expected is None:
        return
    with pack.open("rb") as handle:
        header = handle.read(4 * 1024 * 1024)
    key_index = header.find(GGUF_GENERAL_ARCHITECTURE_KEY)
    if key_index < 0:
        raise ResultSidecarError(f"pack missing general.architecture metadata: {pack}")
    window = header[key_index : key_index + 1024]
    if QWEN3_ASR_LEGACY_GENERAL_ARCHITECTURE in window:
        raise ResultSidecarError(
            f"pack uses legacy qwen general.architecture 'qwen3asr': {pack}"
        )
    if expected not in window:
        raise ResultSidecarError(
            f"pack general.architecture mismatch for {model}: expected {expected.decode()}: {pack}"
        )
    if model == "diarizen-large-s80-v2":
        for marker in DIARIZEN_REQUIRED_HEADER_MARKERS:
            if marker not in header:
                raise ResultSidecarError(
                    f"pack missing DiariZen license provenance marker {marker.decode(errors='replace')}: {pack}"
                )


def pack_path(repo_root: Path, model: str, quant: str) -> Path:
    return repo_root / "tmp" / "publish" / model / "packs" / f"{model}-{quant}.oasr"


def result_path(repo_root: Path, model: str, quant: str) -> Path:
    return repo_root / "tmp" / "publish" / model / "packs" / f"{model}.{quant}.result.json"


def validate_nemotron_header(pack: Path, quant: str) -> None:
    # Bind each precision to its own pinned source, even for recovered packs.
    # Full tensor validation remains the CLI verifier's responsibility.
    entry = load_publish_catalog()["nemotron-3-diarization"]
    if quant not in entry["candidate_quants"]:
        raise ResultSidecarError(f"undeclared Nemotron candidate quant: {quant}")
    upstream = entry["upstream_repo"]
    revision = entry["source_revision"]
    digest = entry["source_sha256"]
    if quant == "q8_0":
        (spec,) = entry["extra_sources"]
        upstream, revision = spec.split(":", 1)[0].split("@")
        digest = entry["q8_source_sha256"]
    fields = {
        "general.architecture": entry["registry_id"],
        "openasr.model.id": entry["registry_id"],
        "openasr.model.family": entry["family"],
        "openasr.quantization": quant,
        "openasr.source.name": upstream,
        "openasr.source.revision": revision,
        "openasr.source.sha256": digest,
        "openasr.license.name": entry["license_name"],
        "openasr.license.source": entry["license_source"],
    }
    # The pinned converter emits GGUF v3 with only STRING and UINT32
    # metadata. Bound both bytes and iterations independently of file claims.
    metadata_limit = 16 * 1024
    with pack.open("rb") as handle:
        header = io.BytesIO(handle.read(metadata_limit))

    def read(size: int) -> bytes:
        if size > metadata_limit:
            raise ResultSidecarError(f"oversized Nemotron GGUF string: {pack}")
        data = header.read(size)
        if len(data) != size:
            raise ResultSidecarError(f"truncated or oversized Nemotron GGUF metadata: {pack}")
        return data

    def string() -> str:
        (length,) = struct.unpack("<Q", read(8))
        try:
            return read(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ResultSidecarError(f"invalid Nemotron GGUF UTF-8: {pack}") from exc

    magic, version, tensors, count = struct.unpack("<4sIQQ", read(24))
    if (magic, version, tensors) != (b"GGUF", 3, 360) or count > 64:
        raise ResultSidecarError(f"invalid Nemotron GGUF header: {pack}")
    metadata: dict[str, str | int] = {}
    for _ in range(count):
        key = string()
        if not key or key in metadata:
            raise ResultSidecarError(f"empty or duplicate Nemotron GGUF key: {pack}")
        (kind,) = struct.unpack("<I", read(4))
        if kind == 8:
            metadata[key] = string()
        elif kind == 4:
            metadata[key] = struct.unpack("<I", read(4))[0]
        else:
            raise ResultSidecarError(f"unsupported Nemotron GGUF metadata type {kind}: {pack}")
    for key, value in fields.items():
        if metadata.get(key) != value:
            raise ResultSidecarError(f"missing or invalid Nemotron {key}: {pack}")


def build_sidecar(model: str, quant: str, pack: Path) -> dict:
    if quant not in QUANT_METADATA:
        raise ResultSidecarError(f"unsupported quant id: {quant}")
    if pack.suffix != ".oasr":
        raise ResultSidecarError(f"pack must use .oasr extension: {pack}")
    if not pack.exists():
        raise ResultSidecarError(f"pack missing: {pack}")
    if not pack.is_file():
        raise ResultSidecarError(f"pack is not a file: {pack}")
    size = pack.stat().st_size
    if size <= 0:
        raise ResultSidecarError(f"pack is empty: {pack}")
    validate_pack_runtime_metadata(model, pack)
    if model == "nemotron-3-diarization":
        validate_nemotron_header(pack, quant)
    return {
        "model": model,
        "quant": quant,
        "cli_token": QUANT_METADATA[quant].cli_token,
        "pack": str(pack),
        "size_bytes": size,
        "sha256": sha256_file(pack),
    }


def read_existing(path: Path) -> dict:
    try:
        data = load_json(path)
    except json.JSONDecodeError as error:
        raise ResultSidecarError(f"invalid existing result sidecar: {path}: {error}") from error
    if not isinstance(data, dict):
        raise ResultSidecarError(f"existing result sidecar is not an object: {path}")
    return data


def write_or_verify_result(result: Path, expected: dict) -> None:
    if result.exists():
        existing = read_existing(result)
        if existing != expected:
            relocated = {**existing, "pack": expected["pack"]}
            if relocated == expected:
                atomic_write_json(result, expected, compact=True)
                return
            raise ResultSidecarError(f"existing result sidecar mismatch: {result}")
        return
    atomic_write_json(result, expected, compact=True)


def materialize_quant(repo_root: Path, model: str, quant: str) -> Path:
    pack = pack_path(repo_root, model, quant)
    result = result_path(repo_root, model, quant)
    sidecar = build_sidecar(model, quant, pack)
    result.parent.mkdir(parents=True, exist_ok=True)
    write_or_verify_result(result, sidecar)
    return result


def materialize_model(
    *,
    repo_root: Path,
    catalog_path: Path,
    model: str,
    quants: Iterable[str] | None = None,
) -> list[Path]:
    selected = list(quants) if quants is not None else catalog_quants(catalog_path, model)
    known = set(catalog_quants(catalog_path, model))
    unknown = sorted(set(selected) - known)
    if unknown:
        raise ResultSidecarError(f"quant not in publish catalog for {model}: {', '.join(unknown)}")
    return [materialize_quant(repo_root, model, quant) for quant in selected]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--repo-root", type=Path, default=repo_root(SCRIPT_DIR))
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--quant", action="append", dest="quants")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        results = materialize_model(
            repo_root=args.repo_root.resolve(),
            catalog_path=args.catalog,
            model=args.model,
            quants=args.quants,
        )
    except ResultSidecarError as error:
        raise SystemExit(str(error)) from None
    for result in results:
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
