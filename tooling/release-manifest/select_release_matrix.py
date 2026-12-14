#!/usr/bin/env python3
"""Filter the release-binaries matrix before any build job is instantiated."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from windows_shared_plugin import shared_row


MATRIX_PATH = Path(__file__).resolve().parent / "release_binaries_matrix.json"


def load_matrix(path: Path = MATRIX_PATH) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit(f"{path} must contain a JSON array")
    return rows


def known_targets(rows: list[dict[str, Any]]) -> list[str]:
    targets: list[str] = []
    for row in rows:
        target = row.get("target")
        if isinstance(target, str):
            targets.append(target)
    return targets


def select_matrix(rows: list[dict[str, Any]], only_target: str) -> list[dict[str, Any]]:
    # The input also defines the per-target qualification cells. Keep it
    # intact for diagnostics and signing. Coalesce only the physical builds.
    if only_target:
        exact = [row for row in rows if row.get("target") == only_target]
        if exact:
            return exact
    builds = []
    grouped = set()
    for row in rows:
        provider = row.get("provider")
        if (row.get("distribution") == "plugin" and provider in {"cuda", "hip"}
                and not row.get("experimental")):
            if provider not in grouped:
                builds.append(shared_row(provider, rows))
                grouped.add(provider)
        else:
            builds.append(row)
    if not only_target:
        return builds
    selected = [row for row in builds if row.get("target") == only_target]
    if not selected:
        expected = ", ".join(dict.fromkeys(known_targets(rows + builds)))
        raise SystemExit(
            f"unknown only_target {only_target!r}; expected one of: {expected}"
        )
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-target", default="")
    args = parser.parse_args()
    selected = select_matrix(load_matrix(), args.only_target)
    sys.stdout.write(json.dumps(selected, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
