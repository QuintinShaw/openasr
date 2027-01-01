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
import sys

import backend_catalog as catalog
import gh_release
import qualification_manifest as qualification
import release_completeness as release
import release_metadata as metadata
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "publish-model" / "scripts"))
from check_catalog_consistency import check_manifest_binding


def require(condition, message):
    if not condition:
        raise ValueError(message)


def version_tuple(version):
    require(re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version),
            "invalid release version")
    return tuple(map(int, version.split(".")))


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args])


POLICY = "tooling/release-manifest/backend_reuse.json"
REFERENCE = "windows-backend-reference.json"


def policy(target, commit=None):
    version_tuple(target)
    rules = json.loads(git("show", f"{commit}:{POLICY}") if commit else Path(POLICY).read_bytes(),
                       object_pairs_hook=metadata._unique)
    row = rules.get(target)
    if target in rules:
        fields = {"source", "source_commit", "review"}
        require(isinstance(row, dict) and set(row) in (fields, fields | {"review_commit"}),
                "invalid backend reuse policy")
        if "review_commit" in row:
            require(isinstance(row["review_commit"], str)
                    and re.fullmatch("[0-9a-f]{40}", row["review_commit"])
                    and isinstance(row["review"], dict), "invalid review commit")
        require((0, 2, 3) <= version_tuple(row["source"]) < version_tuple(target),
                "invalid backend source")
        require(re.fullmatch("[0-9a-f]{40}", row["source_commit"]), "invalid source commit")
    return row


# Only existing regular files with unchanged modes can differ from a
# reviewed tree. Never exempt a directory or extension: the CLI embeds
# Markdown, and workflows other than catalog delivery can build binaries.
REVIEW_ONLY = frozenset({
    POLICY,
    "README.md",
    "docs/RELEASING.md",
    ".github/workflows/deploy-catalog.yml",
    "scripts/deploy-catalog-edgeone.sh",
    "tooling/release-manifest/README.md",
    "tooling/release-manifest/backend_reference.py",
    "tooling/release-manifest/backend_reference_test.py",
    "tooling/release-manifest/catalog_replicas_test.py",
    "tooling/release-manifest/model_addition.py",
    "tooling/release-manifest/model_addition_test.py",
})


def tree(commit):
    result = {}
    for row in git("ls-tree", "-rz", commit).split(b"\0"):
        if row:
            meta, raw = row.split(b"\t", 1)
            result[raw.decode()] = meta
    return result


def review_inputs(commit, target, row):
    anchor = row.get("review_commit")
    if anchor is None:
        return inputs(commit, target, reviewed=True)
    require(git("rev-parse", "--verify", anchor + "^{commit}").decode().strip() == anchor
            and git("merge-base", anchor, commit).decode().strip() == anchor,
            "review commit must be an ancestor of the release")
    original, current = tree(anchor), tree(commit)
    for name in sorted(original.keys() | current.keys()):
        old, new = original.get(name), current.get(name)
        if old != new:
            require(name in REVIEW_ONLY and old and new
                    and old.startswith((b"100644 blob ", b"100755 blob "))
                    and old.split()[0] == new.split()[0],
                    f"changed input requires a new compatibility review: {name}")
    # Verify the original receipts verbatim, never rebind them to a later digest.
    return inputs(anchor, target, reviewed=True)


def inputs(commit, version, *, reviewed=False, host_surface=None):
    # Compare the complete release recipe, not a hand-picked list of C++ files.
    # Ignore only non-plugin content and the workspace's own version fields.
    rows = {}
    for name, meta in tree(commit).items():
        # A review cannot hash itself. Changed-input reviews also bind CLI
        # and catalog changes that the stricter plugin recipe comparison ignores.
        if name == POLICY:
            continue
        if not reviewed and name.startswith(("skills/openasr/", "crates/openasr-cli/src/")):
            continue
        if not reviewed and name in {"model-registry/" + n for n in (
            "catalog.json", "catalog.signature.json", "catalog.public.json",
            "catalog.public.signature.json", "catalog.epoch",
        )}:
            continue
        rows[name] = meta.decode()
    if host_surface is not None:
        # v4 binds the compiled host surface. Review receipts still bind the entire tree.
        pin = "crates/openasr-core/third_party/openasr-ggml"
        require(not reviewed and re.fullmatch(r"[a-f0-9]{64}", host_surface)
                and re.fullmatch(r"160000 commit [a-f0-9]{40}", rows.get(pin, "")),
                "invalid ggml surface or submodule")
        rows[pin] = "host-surface-sha256 " + host_surface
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


def validate_review(review, digest, source_commit, target, entries):
    """Review is a protected-tree maintainer decision, not an automated hardware attestation."""
    require(isinstance(review, dict) and set(review) == {"inputs_sha256", "host_abi", "runs"}
            and review["inputs_sha256"] == digest, "missing or stale compatibility review")
    runs = review["runs"]
    require(isinstance(runs, dict) and set(runs) == {"cuda", "hip", "vulkan"},
            "incomplete device coverage")
    for provider, run in runs.items():
        require(isinstance(run, dict) and set(run) == {"receipt", "sha256"},
                "missing device receipt")
        receipt = run["receipt"]
        require(hashlib.sha256(catalog.json_bytes(receipt)).hexdigest() == run["sha256"],
                "device receipt digest mismatch")
        entry = entries.get(receipt["backend_id"])
        require(entry and entry["vendor"] == provider and entry["activation"] == {"state": "local-trial"}
                and entry["host_abi"]["fingerprint"] == review["host_abi"], "wrong device pack")
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 .()_+-]{2,95}", receipt["device"])
                and re.fullmatch(r"[0-9]+(?:[.][0-9]+)+", receipt["driver"]),
                "invalid device identity")
        for key in ("tested_exe_sha256", "transcript_sha256", "log_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", receipt[key]), "invalid evidence digest")
        require(receipt == {
            "inputs_sha256": digest,
            "source_commit": source_commit,
            "target": target,
            "backend_id": entry["id"],
            "files": {f["role"]: f["sha256"] for f in entry["files"]},
            "device": receipt["device"],
            "driver": receipt["driver"],
            "tested_exe_sha256": receipt["tested_exe_sha256"],
            "transcript_sha256": receipt["transcript_sha256"],
            "log_sha256": receipt["log_sha256"],
            "checks": ["load", "local-check", "transcribe", "reuse-installed", "reject-tamper"],
        }, "device receipt differs from reviewed inputs")
    require(len({r["receipt"]["log_sha256"] for r in runs.values()}) == 3, "duplicate device log")


def check_inputs(source, target, commits, row, *, host_surface=None):
    before = inputs(commits[source], source, host_surface=host_surface)
    after = inputs(commits[target], target, host_surface=host_surface)
    if row is not None:
        require((row["source"], row["source_commit"]) == (source, commits[source]),
                "unexpected backend source")
    if before == after and (row is None or "review_commit" not in row):
        return before, after, None
    require(row is not None and row["review"], "plugin build inputs changed without reviewed compatibility")
    review = row["review"]
    entries = catalog.backend_entries(metadata._read(Path("model-registry/catalog.public.json")))
    validate_review(review, review_inputs(commits[target], target, row), commits[source], target,
                    {k: v for k, v in entries.items() if v["version"] == source})
    return before, after, review


def _verified_catalog(path: Path, signature: Path) -> dict:
    check_manifest_binding(
        label=str(path), catalog_path=path, manifest_path=signature, allow_dev_key=False,
    )
    return json.loads(path.read_bytes())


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
    tracked = git("ls-tree", commits[target], "--", POLICY)
    row = policy(target, commits[target]) if tracked else None
    status = json.loads(subprocess.check_output([
        "gh", "release", "view", "v" + source, "--repo", qualification.ATTESTATION_REPOSITORY,
        "--json", "isDraft,isPrerelease,tagName",
    ]))
    require(status == {"tagName": "v" + source, "isDraft": False, "isPrerelease": False},
            "backend source must be a published stable release")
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
    require(catalog.host_abi_compatible(hosts[source], hosts[target]), "incompatible BackendHostAbi")
    fingerprint, target_inputs, review = check_inputs(
        source, target, commits, row, host_surface=hosts[source].get("ggml_host_surface_sha256")
    )
    if review:
        require(review["host_abi"] == hosts[target]["fingerprint"], "reviewed ABI differs from release host")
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
        require(catalog.host_abi_compatible(row["host_abi"], hosts[target]), "pack ABI differs from host")
        require(entries.get(row["id"]) == row and row["activation"] == {"state": "local-trial"},
                "missing, revoked or changed backend")
    if review:
        ids = {metadata._read(path)["id"] for path in paths}
        require(all(r["receipt"]["backend_id"] in ids for r in review["runs"].values()),
                "reviewed pack missing from original release")
    return {
        "target_inputs_sha256": target_inputs, "compatibility_review": review,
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
