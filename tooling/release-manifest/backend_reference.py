"""Resolve immutable, already published Windows packs for a compatible host."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib
import shutil

import backend_catalog as catalog
import gh_release
import qualification_manifest as qualification
import release_completeness as release
import release_metadata as metadata
from preview_backend_catalog_0493 import _verified_catalog


def require(condition, message):
    if not condition:
        raise ValueError(message)


def version_tuple(version):
    require(re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version),
            "invalid release version")
    return tuple(map(int, version.split(".")))


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def inputs(commit, version):
    # Compare the complete release recipe, not a hand-picked list of C++ files.
    # Ignore only non-plugin content and the workspace's own version fields.
    rows = {}
    for row in git("ls-tree", "-rz", commit).split(b"\0"):
        if not row:
            continue
        meta, raw = row.split(b"\t", 1)
        name = raw.decode()
        if name.startswith(("skills/openasr/", "crates/openasr-cli/src/")):
            continue
        if name in {"model-registry/" + n for n in (
            "catalog.json", "catalog.signature.json", "catalog.public.json",
            "catalog.public.signature.json", "catalog.epoch",
        )}:
            continue
        rows[name] = meta.decode()
    for name in ("Cargo.toml", "Cargo.lock", "tooling/system-audio-check/Cargo.lock"):
        require(rows[name].startswith("100644 blob "), "unexpected manifest mode")
        data = tomllib.loads(git("show", f"{commit}:{name}").decode())
        if name == "Cargo.toml":
            require(data["workspace"]["package"].pop("version") == version, "wrong workspace version")
        else:
            for package in data["package"]:
                if "source" not in package and package["name"].startswith("openasr-") and package["name"] != "openasr-system-audio-check":
                    require(package.pop("version") == version, "wrong local dependency version")
        rows[name] = data
    policy = re.findall(rb'"(local-trial-v[^"]+)"', git("show", f"{commit}:crates/openasr-core/build.rs"))
    require(policy == [b"local-trial-v2-rescue"], "unsupported activation contract")
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def current_catalog(work):
    root = Path("model-registry")
    # Snapshot once. Never compare a later checkout to an earlier verification.
    path = work / "catalog.public.json"
    signature = work / "catalog.public.signature.json"
    for dest in (path, signature):
        shutil.copyfile(root / dest.name, dest)
    document = _verified_catalog(path, signature)
    manifest = metadata._read(signature)
    require(manifest["catalog_epoch"] == int((root / "catalog.epoch").read_text()), "stale catalog epoch")
    for host in ("catalog.openasr.org", "catalog.openasr.cn"):
        for name, expected in (("catalog.json", path), ("catalog.signature.json", signature)):
            remote = work / (host + "-" + name)
            subprocess.run(["curl", "-q", "-fsS", "--max-time", "45", "-H", "Cache-Control: no-cache",
                            f"https://{host}/v1/{name}", "-o", str(remote)], check=True)
            require(remote.read_bytes() == expected.read_bytes(), "live catalog differs from signed checkout")
    return document, manifest


def resolve(source, target, root, staged_host=None):
    require((0, 2, 3) <= version_tuple(source) < version_tuple(target), "expected a previous v2 release")
    commits = {}
    for version in (source, target):
        sha = git("rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}").decode().strip()
        require(re.fullmatch("[0-9a-f]{40}", sha), "missing release commit")
        commits[version] = sha
    fingerprint = inputs(commits[source], source)
    require(fingerprint == inputs(commits[target], target), "plugin build inputs changed")
    hosts, host_digests = {}, {}
    for version in (source, target):
        name = f"openasr-{version}-windows-x86_64-neutral.zip"
        host = root / name
        if version == target and staged_host is not None:
            # A build plan can reject incompatible hosts before the aggregate
            # attestation exists. It is never sufficient for verification.
            release.verify_tag(version, commits[version])
            require(staged_host.name == name, "wrong staged neutral host")
            shutil.copyfile(staged_host, host)
            host_digests[version] = catalog.sha256_size(host)[0]
            hosts[version] = qualification._host_archive_identity(host)[1]
            continue
        gh_release.download_asset("v" + version, name, root, repository=qualification.ATTESTATION_REPOSITORY)
        subjects = release.verified_build_subjects(version, root, commits[version], host)
        qualification._require_attested(subjects, host)
        host_digests[version] = subjects[name]
        hosts[version] = qualification._host_archive_identity(host)[1]
        if version == source:
            source_subjects = subjects
    require(hosts[source] == hosts[target], "incompatible BackendHostAbi")
    gh_release.download_asset("v" + source, metadata.CANDIDATE, root,
                              repository=qualification.ATTESTATION_REPOSITORY)
    candidate = root / metadata.CANDIDATE
    qualification._require_attested(source_subjects, candidate)
    packs = metadata.pack_bytes(candidate, source)
    for name, data in packs.items():
        (root / name).write_bytes(data)
    names = release.backend_payload_names(source, root, source_subjects)
    paths = [root / name for name in packs]
    for name in names:
        gh_release.download_url(f"https://dl.openasr.org/core/v{source}/{name}", root / name)
    catalog.verify_release_assets(paths, root, source)
    live, manifest = current_catalog(root)
    entries = catalog.backend_entries(live)
    catalog.verify_backend_compatibility(live, live, release=True, release_version=target)
    for path in paths:
        row = metadata._read(path)
        require(row["host_abi"] == hosts[target], "pack ABI differs from host")
        require(entries.get(row["id"]) == row and row["activation"] == {"state": "local-trial"},
                "missing, revoked or changed backend")
    return {
        "neutral_sha256": host_digests,
        "source_version": source, "target_version": target, "commits": commits,
        "activation_contract": "local-trial-v2-rescue", "host_abi": hosts[target],
        "inputs_sha256": fingerprint, "catalog_epoch": manifest["catalog_epoch"],
        "catalog_sha256": manifest["catalog_sha256"], "candidate_sha256": source_subjects[metadata.CANDIDATE],
        "packs": {name: source_subjects[name] for name in packs},
        "assets": {name: source_subjects[name] for name in names},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "verify"])
    parser.add_argument("target")
    parser.add_argument("--reuse-from", required=True)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--staged-host", type=Path,
                        help="prepare only: exact neutral ZIP before aggregate attestation")
    parser.add_argument("--dry-run", action="store_true",
                        help="check inputs without writing a reference (reads release and CDN data)")
    args = parser.parse_args()
    if args.mode == "verify" and args.staged_host:
        parser.error("preflight must independently verify the attested target host")
    with tempfile.TemporaryDirectory() as temp:
        ref = resolve(args.reuse_from.removeprefix("v"), args.target.removeprefix("v"), Path(temp), args.staged_host)
    data = catalog.json_bytes(ref)
    if args.mode == "prepare":
        if args.staged_host:
            print("Build plan only. Requires independent target attestation before use.")
        if not args.dry_run:
            with args.reference.open("xb") as out:
                out.write(data)
    else:
        require(args.reference.read_bytes() == data, "backend reference differs from verified inputs")
    print(f"Checked {len(ref['packs'])} packs and {len(ref['assets'])} original assets "
          f"from v{ref['source_version']} for v{ref['target_version']}. No GPU build or catalog mutation.")


if __name__ == "__main__":
    main()
