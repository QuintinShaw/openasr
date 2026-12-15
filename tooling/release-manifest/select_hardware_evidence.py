"""Select exact per-backend witnesses; callers must verify attestations and audits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import backend_hardware_evidence as hardware
import gh_release


def select(catalog: dict, version: str, backend_id: str, run_roots: list[Path]) -> dict:
    required: dict[str, str | None] = {backend_id: None}
    for entry in catalog.get("backends", []):
        if not isinstance(entry, dict) or entry.get("vendor") not in {"cuda", "hip", "vulkan"} or str(entry.get("version")) != version:
            continue
        activation = entry.get("activation", {"state": "published-inert"})
        if not isinstance(activation, dict):
            raise ValueError("malformed catalog activation")
        if activation.get("state") in {"qualified", "activated"}:
            digest = activation.get("hardware_evidence_sha256")
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("missing or invalid hardware evidence binding")
            key = entry.get("id")
            if not isinstance(key, str) or (key in required and required[key] not in (None, digest)):
                raise ValueError("duplicate or invalid backend identity")
            required[key] = digest
    candidates: dict[str, list[tuple[Path, Path, str]]] = {}
    for root in run_roots:
        evidence_paths = sorted(root.rglob("backend-hardware-evidence-*.json"))
        raw_paths = sorted(root.rglob("backend-hardware-audit-*.json"))
        if len(evidence_paths) != 1 or len(raw_paths) != 1:
            raise ValueError(f"expected one hardware evidence and raw audit in {root}")
        evidence, identity = hardware._common_evidence_identity(evidence_paths[0])
        raw = hardware._read(raw_paths[0])
        if evidence.get("evidence_sha256") != hardware._canonical_sha256(raw):
            raise ValueError(f"hardware audit does not match {evidence_paths[0]}")
        candidates.setdefault(identity[2], []).append((evidence_paths[0], raw_paths[0], hardware._canonical_sha256(evidence)))
    selected = []
    for key, binding in sorted(required.items()):
        matching = [item for item in candidates.get(key, []) if binding is None or item[2] == binding]
        if not matching:
            raise ValueError(f"backend {key} lacks its exact hardware evidence")
        selected.append(matching[0])
    names = set()
    for _, raw_path, _ in selected:
        for item in hardware._read(raw_path).get("attested_release_subjects", []):
            name = item.get("filename") if isinstance(item, dict) else None
            if not isinstance(name, str):
                raise ValueError("hardware audit has an unsafe release subject")
            # Shell callers read one subject per line. Validate before
            # projection, using the same basename rules as the downloader.
            names.add(gh_release._safe_name(name))
    return {"evidence": [str(x[0]) for x in selected], "raw": [str(x[1]) for x in selected], "subjects": sorted(names)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--backend-id", required=True)
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(select(hardware._read(args.catalog), args.version, args.backend_id, args.run_root)))


if __name__ == "__main__":
    main()
