#!/usr/bin/env python3
"""Prepare or verify the exact #493 historical lookup recovery."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from backend_catalog import BackendCatalogError, backend_entries, json_bytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "publish-model" / "scripts"))
from check_catalog_consistency import (
    GateFailure,
    canonical_json_bytes,
    check_manifest_binding,
    load_manifest,
    run_gate,
)


HISTORICAL_ABI = "6e62deda50a1d583f945e2ebfb63434e3e9b7f38c5a7d25c9f300241fd33d6da"
# Archive 493d0f31e96d9c99a7c7279fa0884164cf312641, before the first collision.
ARCHIVE_CATALOG_SHA256 = "a68d2e8ad878409ff8dc2ea21910a7194a2cfd38913739d65478d3466261eb3a"
# Exact entries introduced by be1dee209114c3ceff1be7509a8ff819e529e26d.
# Any later row mutation, including qualification or revocation, blocks recovery.
REPLACED_ENTRIES_SHA256 = "f548db0eb7709b011767aa4d7b5fb8c79d09f6ee4f3e742093aa01ab2c12b6f3"
RESTORED_ENTRIES_SHA256 = "3abd879673dbfdadd5889492253b27e8858fba0bedba43d5f54bae124ff0721a"
ENTRY_COUNT = 21


def _verified_catalog(path: Path, signature: Path) -> dict:
    check_manifest_binding(
        label=str(path), catalog_path=path, manifest_path=signature, allow_dev_key=False,
    )
    return json.loads(path.read_bytes())


def _historical_slot(catalog: dict) -> dict:
    return {
        backend_id: entry for backend_id, entry in backend_entries(catalog).items()
        if entry["host_abi"]["fingerprint"] == HISTORICAL_ABI
    }


def _slot_sha256(slot: dict) -> str:
    rows = [slot[backend_id] for backend_id in sorted(slot)]
    return hashlib.sha256(canonical_json_bytes(rows)).hexdigest()


def verify_recovery(current: dict, candidate: dict) -> None:
    displaced = _historical_slot(current)
    restored = _historical_slot(candidate)
    if len(displaced) != ENTRY_COUNT or displaced.keys() != restored.keys():
        raise BackendCatalogError("the historical ABI does not have exactly the known 21 slots")
    if _slot_sha256(displaced) != REPLACED_ENTRIES_SHA256:
        raise BackendCatalogError("the 0.2.0 slot differs from the signed original replacement")
    if _slot_sha256(restored) != RESTORED_ENTRIES_SHA256:
        raise BackendCatalogError("the restored slot differs from the signed 0.1.41 original")
    expected = {
        **current,
        "backends": [restored.get(entry["id"], entry) for entry in current["backends"]],
    }
    if canonical_json_bytes(candidate) != canonical_json_bytes(expected):
        raise BackendCatalogError("the recovery changes content outside the exact 21 entries")


def recovery_preview(current: dict, archive: dict) -> dict:
    original = _historical_slot(archive)
    candidate = {
        **current,
        "backends": [original.get(entry["id"], entry) for entry in current["backends"]],
    }
    verify_recovery(current, candidate)
    return candidate


def _archive(args: argparse.Namespace) -> dict:
    archive = _verified_catalog(args.archive, args.archive_signature)
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_CATALOG_SHA256:
        raise BackendCatalogError("archive is not the original signed 0.1.41 public catalog")
    return archive


def _archive_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-signature", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)


def _prepare(args: argparse.Namespace) -> None:
    registry = args.registry_dir
    failures = run_gate(registry_dir=registry, allow_dev_key=False)
    if failures:
        raise BackendCatalogError("; ".join(failures))
    archive = _archive(args)
    names = ("catalog.json", "catalog.public.json")
    documents = {
        name: recovery_preview(json.loads((registry / name).read_bytes()), archive)
        for name in names
    }
    epoch = int((registry / "catalog.epoch").read_text(encoding="utf-8").strip()) + 1
    args.output_directory.mkdir()
    for name, value in documents.items():
        (args.output_directory / name).write_bytes(json_bytes(value))
    (args.output_directory / "catalog.epoch").write_text(f"{epoch}\n", encoding="utf-8")
    print(f"Wrote unsigned full and public recoveries at epoch {epoch} to {args.output_directory}")


def _verify(args: argparse.Namespace) -> None:
    if bool(args.previous_signature) != bool(args.candidate_signature):
        raise BackendCatalogError("provide both signature paths for signed recovery verification")
    if args.previous_signature:
        previous = _verified_catalog(args.previous, args.previous_signature)
        candidate = _verified_catalog(args.candidate, args.candidate_signature)
        if load_manifest(args.previous_signature)["catalog_epoch"] >= load_manifest(
            args.candidate_signature
        )["catalog_epoch"]:
            raise BackendCatalogError("the recovery epoch must increase")
    else:
        previous = json.loads(args.previous.read_bytes())
        candidate = json.loads(args.candidate.read_bytes())
    verify_recovery(previous, candidate)


def _preview(args: argparse.Namespace) -> None:
    current = _verified_catalog(args.current, args.current_signature)
    candidate = recovery_preview(current, _archive(args))
    epoch = load_manifest(args.current_signature)["catalog_epoch"] + 1
    args.output_directory.mkdir()
    output = args.output_directory / "catalog.recovery-preview.json"
    output.write_bytes(json_bytes(candidate))
    (args.output_directory / "catalog.epoch").write_text(f"{epoch}\n", encoding="utf-8")
    print(f"Wrote unsigned recovery preview for 21 historical entries at epoch {epoch} to {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preview = subparsers.add_parser("preview")
    preview.add_argument("--current", type=Path, required=True)
    preview.add_argument("--current-signature", type=Path, required=True)
    _archive_args(preview)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--registry-dir", type=Path, required=True)
    _archive_args(prepare)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--previous", type=Path, required=True)
    verify.add_argument("--previous-signature", type=Path)
    verify.add_argument("--candidate", type=Path, required=True)
    verify.add_argument("--candidate-signature", type=Path)
    args = parser.parse_args()
    try:
        {"preview": _preview, "prepare": _prepare, "verify": _verify}[args.command](args)
    except (GateFailure, OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
