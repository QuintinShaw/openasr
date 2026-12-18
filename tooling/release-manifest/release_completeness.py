#!/usr/bin/env python3
"""Single source for GitHub Release completeness: required vs optional assets.

The formal release completeness gate must see draft releases (contents:write)
and must derive qualification filenames from ``qualification_manifest.artifact_cell``,
the same helper that compiles the inert manifests. Experimental matrix rows may
appear on the release when they succeed; they are optional, never required.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import gh_release
from backend_catalog import release_activation
import qualification_manifest
import release_metadata as metadata
import windows_shared_plugin

MATRIX_PATH = Path(__file__).resolve().parent / "release_binaries_matrix.json"
LOCK_ASSET_SUFFIX = "-qualification-mutation.lock"


class CompletenessError(ValueError):
    pass


def load_matrix(path: Path = MATRIX_PATH) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise CompletenessError(f"{path} must contain a JSON array")
    return rows


def _archive_name(version: str, row: dict[str, Any]) -> str:
    asset = row.get("asset")
    ext = row.get("archive_ext")
    if not isinstance(asset, str) or not asset or not isinstance(ext, str) or not ext:
        raise CompletenessError(f"matrix row {row.get('target')!r} lacks asset/archive_ext")
    return f"openasr-{version}-{asset}.{ext}"


def required_cli_archives(version: str, matrix: list[dict[str, Any]]) -> set[str]:
    names = {
        f"openasr-{version}-xcframework.zip",
        f"openasr-{version}-xcframework.zip.sha256",
    }
    for row in matrix:
        if not isinstance(row, dict) or row.get("experimental") or row.get("distribution") == "plugin":
            continue
        names.add(_archive_name(version, row))
    return names


def optional_experimental_archives(version: str, matrix: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for row in matrix:
        if not isinstance(row, dict) or not row.get("experimental"):
            continue
        names.add(_archive_name(version, row))
    return names


def backend_pack_names(matrix: list[dict[str, Any]]) -> list[str]:
    # The compiler's reviewed logical targets are the release contract too.
    # Validate them before downloads, even when no DLLs are being built.
    for provider in ("cuda", "hip"):
        windows_shared_plugin.plan(provider, matrix)
    names: list[str] = []
    for row in matrix:
        if not isinstance(row, dict) or row.get("experimental"):
            continue
        provider = row.get("provider")
        if provider in ("cuda", "hip", "vulkan") and row.get("distribution") != "plugin":
            raise CompletenessError(f"unexpected non-plugin {provider} backend entry")
        if provider == "cuda":
            names.append(f"backend-pack-cuda-sm_{row['cuda_gpu_target']}.json")
        elif provider == "hip":
            names.append(f"backend-pack-hip-{row['hip_gpu_target']}.json")
        elif provider == "vulkan":
            names.append("backend-pack-vulkan-generic.json")
    if names.count("backend-pack-vulkan-generic.json") != 1 or len(names) != len(set(names)):
        raise CompletenessError("expected unique backend entries and one generic Vulkan plugin")
    return names


def require_backend_packs(root: Path, names: list[str]) -> None:
    expected = set(names)
    actual = {str(p.relative_to(root)) for p in root.rglob("backend-pack-*.json")}
    invalid = sorted(name for name in actual if not (root / name).is_file() or (root / name).is_symlink())
    if expected != actual or invalid:
        raise CompletenessError(
            f"backend pack mismatch: missing={sorted(expected - actual)} "
            f"unexpected={sorted(actual - expected)} invalid={invalid}"
        )


def _payload_filenames(entry: dict[str, Any], source: str) -> list[str]:
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        raise CompletenessError(f"{source} has no files")
    names: list[str] = []
    for file in files:
        name = file.get("filename") if isinstance(file, dict) else None
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise CompletenessError(f"{source} has unsafe filename {name!r}")
        names.append(name)
    return names


def verified_subjects(verified: object) -> dict[str, str]:
    """Read the statement authenticated by gh, never an unsigned bundle payload."""
    if not isinstance(verified, list) or len(verified) != 1:
        raise CompletenessError("expected exactly one verified build statement")
    _, subjects = qualification_manifest.statement_subjects(verified[0]["verificationResult"]["statement"])
    return subjects


def verify_publication_subjects(
    version: str, root: Path, verified: object, actual: set[str]
) -> None:
    """Bind the physical downloads and logical backend packs to one release build."""
    matrix = load_matrix()
    entries = load_pack_entries(root)
    missing, extra, _ = compare_assets(
        version=version, actual=actual, matrix=matrix, pack_entries=entries
    )
    if missing or extra:
        raise CompletenessError(f"incomplete release: missing={missing}, extra={extra}")
    downloads = required_assets(version, matrix, entries)
    downloads.update(optional_experimental_archives(version, matrix) & actual)
    downloads -= {"SHA256SUMS", f"openasr-{version}-build-provenance.bundle.json"}
    downloads -= ({metadata.index_name(version)} if metadata.indexed_qualifications(version)
                  else {qualification_manifest.manifest_asset_name(version, *qualification_manifest.artifact_cell(e))
                        for e in entries})
    names = [line.split(maxsplit=1)[-1].lstrip("*")
             for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) != len(downloads) or set(names) != downloads:
        raise CompletenessError("SHA256SUMS must name each physical build asset exactly once")
    subjects = verified_subjects(verified)
    if subjects.keys() != downloads | set(backend_pack_names(matrix)):
        raise CompletenessError("attested subject set differs from the release build")
    for name in subjects:
        qualification_manifest._require_attested(subjects, root / name)


def verified_backend_payloads(version: str, pack_dir: Path, expected_commit: str | None = None) -> list[str]:
    """Verify one signed multi-subject statement, then bind every entry and payload."""
    anchor = pack_dir / backend_pack_names(load_matrix())[0]
    subjects = verified_build_subjects(version, pack_dir, expected_commit, anchor)
    return backend_payload_names(version, pack_dir, subjects)


def verify_tag(version: str, expected_commit: str | None) -> str:
    tag = f"v{version}"
    repo = qualification_manifest.ATTESTATION_REPOSITORY
    ref = json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/git/ref/tags/{tag}"]))["object"]
    if ref["type"] != "tag" or not re.fullmatch(r"[0-9a-f]{40}", ref["sha"]):
        raise CompletenessError(f"{tag} is not an annotated tag")
    target = json.loads(subprocess.check_output(
        ["gh", "api", f"repos/{repo}/git/tags/{ref['sha']}"]
    ))["object"]
    if target["type"] != "commit" or not re.fullmatch(r"[0-9a-f]{40}", target["sha"]):
        raise CompletenessError(f"{tag} must point directly to a commit")
    if expected_commit is not None and target["sha"] != expected_commit:
        raise CompletenessError(f"{tag} moved after the workflow resolved it")
    return target["sha"]


def verified_build_subjects(version: str, pack_dir: Path, expected_commit: str | None,
                            anchor: Path) -> dict[str, str]:
    commit = verify_tag(version, expected_commit)
    tag = f"v{version}"
    repo = qualification_manifest.ATTESTATION_REPOSITORY
    bundle = f"openasr-{version}-build-provenance.bundle.json"
    gh_release.download_asset(tag, bundle, pack_dir, repository=repo)
    verified = json.loads(subprocess.check_output([
        "gh", "attestation", "verify", str(anchor), "--repo", repo,
        "--signer-workflow", qualification_manifest.ATTESTATION_SIGNER_WORKFLOW,
        "--source-digest", commit, "--deny-self-hosted-runners",
        "--predicate-type", qualification_manifest.ATTESTATION_PREDICATE_TYPE,
        "--bundle", str(pack_dir / bundle), "--format", "json",
    ]))
    return verified_subjects(verified)


def backend_payload_names(version: str, pack_dir: Path, subjects: dict[str, str]) -> list[str]:
    """Validate the full target set and resolve each immutable payload once."""
    names: dict[str, tuple[Any, Any]] = {}
    if metadata.indexed_packs(version):
        qualification_manifest._require_attested(subjects, pack_dir / metadata.CANDIDATE)
    for pack in backend_pack_names(load_matrix()):
        qualification_manifest._require_attested(subjects, pack_dir / pack)
        entry = json.loads((pack_dir / pack).read_text(encoding="utf-8"))
        provider, target = qualification_manifest.artifact_cell(entry)
        if pack != f"backend-pack-{provider}-{target}.json" or entry.get("version") != version:
            raise CompletenessError(f"{pack} does not match its target or version")
        if entry.get("activation") != release_activation(version):
            raise CompletenessError(f"{pack} does not match the initial release state")
        files = _payload_filenames(entry, pack)
        if sorted(str(f.get("role")) for f in entry["files"]) != ["archive", "plugin"]:
            raise CompletenessError(f"{pack} requires one plugin and one archive")
        for name, record in zip(files, entry["files"]):
            suffix = ".dll" if record["role"] == "plugin" else ".zip"
            if not re.fullmatch(r"openasr-[a-zA-Z0-9._+-]+", name) or not name.endswith(suffix):
                raise CompletenessError(f"{pack} has unexpected payload {name!r}")
            identity = (record.get("sha256"), record.get("size_bytes"))
            if names.setdefault(name, identity) != identity:
                raise CompletenessError(f"conflicting payload declarations for {name}")
            if name not in subjects or subjects[name] != record.get("sha256"):
                raise CompletenessError(f"build provenance does not bind {name}")
    return sorted(names)


def required_from_backend_packs(version: str, entries: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for entry in entries:
        source = str(entry.get("id") or "backend-pack")
        provider, target = qualification_manifest.artifact_cell(entry)
        if metadata.indexed_qualifications(version):
            names.add(metadata.index_name(version))
        else:
            names.add(qualification_manifest.manifest_asset_name(version, provider, target))
        names.update(_payload_filenames(entry, source))
    return names


def optional_qualification_signatures(version: str, entries: list[dict[str, Any]]) -> set[str]:
    """Detached production signatures for the inert qualification manifests.

    They are uploaded locally by sign-and-verify-qualification-manifests.sh
    between the draft build and finalization, so a draft is complete without
    them; finalize-core-release.sh separately requires the full set before
    publication.
    """
    if metadata.indexed_qualifications(version):
        return {metadata.index_name(version, signatures=True)}
    names: set[str] = set()
    for entry in entries:
        provider, target = qualification_manifest.artifact_cell(entry)
        names.add(f"openasr-{version}-qualification-{provider}-{target}.signature.json")
    return names


def required_assets(
    version: str,
    matrix: list[dict[str, Any]],
    pack_entries: list[dict[str, Any]],
) -> set[str]:
    names = required_cli_archives(version, matrix)
    if not metadata.indexed_packs(version):
        names.update(backend_pack_names(matrix))
    names.update(required_from_backend_packs(version, pack_entries))
    names.update(
        {
            "backend-plugin-hints.json",
            "catalog.backends.candidate.json",
            f"openasr-{version}-build-provenance.bundle.json",
            "SHA256SUMS",
        }
    )
    return names


def load_pack_entries(pack_dir: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(pack_dir.glob("backend-pack-*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise CompletenessError(f"{path.name} must contain a JSON object")
        entries.append(value)
    return entries


def compare_assets(
    *,
    version: str,
    actual: set[str],
    matrix: list[dict[str, Any]],
    pack_entries: list[dict[str, Any]],
) -> tuple[list[str], list[str], str | None]:
    required = required_assets(version, matrix, pack_entries)
    optional = optional_experimental_archives(version, matrix)
    optional |= optional_qualification_signatures(version, pack_entries)
    lock_asset = f"openasr-{version}{LOCK_ASSET_SUFFIX}"
    lock = lock_asset if lock_asset in actual else None
    missing = sorted(required - actual)
    extra = sorted(actual - required - optional - ({lock_asset} if lock else set()))
    return missing, extra, lock


def check_locked_layout(
    tag: str, repository: str, root: Path, token: Path, *, publishing: bool
) -> None:
    """Check the remote layout again under the caller's lock, immediately before mutation."""
    version = tag.removeprefix("v")
    assets = gh_release.list_assets(tag, repository)
    remote = {row["name"]: row for row in assets}
    if publishing and (root / "windows-backend-reference.json").is_file():
        import hosted_backend

        if not hosted_backend.plan(version):
            raise CompletenessError("unexpected backend reference")
        lock = f"openasr-{version}{LOCK_ASSET_SUFFIX}"
        names = hosted_backend.expected(version, {p.name for p in root.iterdir()}) | {
            lock, "SHA256SUMS", f"openasr-{version}-build-provenance.bundle.json",
        }
        if len(remote) != len(assets) or remote.keys() != names:
            raise CompletenessError("unexpected locked reference layout")
        signatures = set()
    else:
        entries = load_pack_entries(root)
        missing, extra, lock = compare_assets(
            version=version, actual=set(remote), matrix=load_matrix(), pack_entries=entries
        )
        if len(remote) != len(assets) or missing or extra or not lock:
            raise CompletenessError(f"unexpected locked draft layout: missing={missing}, extra={extra}, lock={lock}")
        signatures = optional_qualification_signatures(version, entries)
        if publishing and not signatures <= remote.keys():
            raise CompletenessError("draft is missing qualification signatures")
    for name, record in remote.items():
        if not publishing and name in signatures:
            continue  # The signer is about to replace just the detached signatures.
        path = token if name == lock else root / name
        if not publishing and name != lock and not path.exists():
            # The signer only fetches backend entries, qualification inputs and the bundle.
            continue
        digest, size = qualification_manifest._sha256_size(path)
        if record.get("digest") != f"sha256:{digest}" or record.get("size") != size:
            raise CompletenessError(f"locked draft changed: {name}")


def _emit_lines(values: list[str]) -> None:
    for value in values:
        sys.stdout.write(f"{value}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    packs = sub.add_parser("pack-names")
    packs.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    packs.add_argument("--pack-dir", type=Path)

    compare = sub.add_parser("compare")
    compare.add_argument("--version", required=True)
    compare.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    compare.add_argument("--pack-dir", type=Path, required=True)
    compare.add_argument("--actual-file", type=Path, required=True)

    locked = sub.add_parser("check-locked")
    locked.add_argument("tag")
    locked.add_argument("repository")
    locked.add_argument("root", type=Path)
    locked.add_argument("token", type=Path)
    locked.add_argument("--publishing", action="store_true")

    args = parser.parse_args()
    try:
        if args.command == "check-locked":
            check_locked_layout(args.tag, args.repository, args.root, args.token, publishing=args.publishing)
            return 0
        if args.command == "pack-names":
            names = backend_pack_names(load_matrix(args.matrix))
            if args.pack_dir is not None:
                require_backend_packs(args.pack_dir, names)
            _emit_lines(names)
            return 0

        matrix = load_matrix(args.matrix)
        pack_entries = load_pack_entries(args.pack_dir)
        actual = {
            line
            for line in args.actual_file.read_text(encoding="utf-8").splitlines()
            if line
        }
        missing, extra, lock = compare_assets(
            version=args.version,
            actual=actual,
            matrix=matrix,
            pack_entries=pack_entries,
        )
        required = sorted(required_assets(args.version, matrix, pack_entries))
        optional = sorted(optional_experimental_archives(args.version, matrix))
        sys.stdout.write("== required ==\n")
        _emit_lines(required)
        sys.stdout.write("== optional experimental ==\n")
        _emit_lines(optional)
        sys.stdout.write("== actual ==\n")
        _emit_lines(sorted(actual))
        if lock:
            sys.stderr.write(
                f"release still has qualification mutation lock {lock}\n"
            )
        if missing:
            sys.stderr.write("release is missing expected asset(s):\n")
            sys.stderr.write("\n".join(missing) + "\n")
        if extra:
            sys.stderr.write("release contains unexpected asset(s):\n")
            sys.stderr.write("\n".join(extra) + "\n")
        if lock or missing or extra:
            return 1
        sys.stdout.write(f"release has all {len(required)} expected assets.\n")
        return 0
    except CompletenessError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    raise SystemExit(main())
