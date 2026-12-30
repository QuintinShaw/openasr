"""Select the physical build and validate a reference-only Windows release."""
import argparse
import json
from pathlib import Path
import sys
import tomllib
import tempfile

import backend_reference as ref
import gh_release as gh
import qualification_manifest as qualification
import release_completeness as release
from backend_reference import REFERENCE, require

REPO = qualification.ATTESTATION_REPOSITORY


def select(rows):
    plugins = [row for row in rows if row.get("distribution") == "plugin"]
    require(len(plugins) == 3 and {row["provider"] for row in plugins} == {"cuda", "hip", "vulkan"}
            and all(row["asset"].startswith("windows-x86_64-") for row in plugins),
            "unexpected plugin matrix")
    retained = [row for row in rows if row not in plugins]
    require(sum(row["asset"] == "windows-x86_64-neutral" for row in retained) == 1,
            "missing neutral host")
    return retained


def tag_commit(version):
    ref.version_tuple(version)
    return ref.git("rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}").decode().strip()


def signed_packs(version):
    root = Path("model-registry")
    live = ref._verified_catalog(root / "catalog.public.json", root / "catalog.public.signature.json")
    return [entry for entry in ref.catalog.backend_entries(live).values()
            if entry["version"] == version]


def plan(target):
    row = ref.policy(target)
    if not row:
        return None
    source = row["source"]
    commits = {version: tag_commit(version) for version in (source, target)}
    require(row == ref.policy(target, commits[target]), "reuse policy changed after tagging")
    # Planning has no target archive yet. resolve() must independently verify both hosts.
    packs = signed_packs(source)
    surface = None
    if packs and all(pack["host_abi"]["schema_version"] == 4 for pack in packs):
        abi = packs[0]["host_abi"]
        require(all(ref.catalog.host_abi_compatible(abi, pack["host_abi"]) for pack in packs),
                "inconsistent source ABI")
        surface = abi["ggml_host_surface_sha256"]
    ref.check_inputs(source, target, commits, row, host_surface=surface)
    return source


def expected(target, actual):
    matrix = [r for r in release.load_matrix() if r.get("distribution") != "plugin"]
    optional = release.optional_experimental_archives(target, matrix)
    return release.required_cli_archives(target, matrix) | (optional & actual) | {REFERENCE}


def verify_set(target, actual, subjects, checksums):
    names = expected(target, actual)
    require(actual == names | {"SHA256SUMS", f"openasr-{target}-build-provenance.bundle.json"},
            "unexpected or missing release asset")
    require(subjects.keys() == names, "unexpected or missing attested subject")
    lines = checksums.splitlines()
    require(len(lines) == len(names) and set(lines) == {
        f"{digest}  {name}" for name, digest in subjects.items()
    }, "checksums differ from attested subjects")


def verify(target, source, root, *, full):
    tag = "v" + target
    actual = set(gh.list_asset_names(tag, REPO))
    if full:
        lock = f"openasr-{target}{release.LOCK_ASSET_SUFFIX}"
        require(lock in actual, "missing finalization lock")
        actual.remove(lock)
    ref_path = root / REFERENCE
    gh.download_assets(tag, [REFERENCE, "SHA256SUMS"], root, repository=REPO)
    subjects = release.verified_build_subjects(target, root, tag_commit(target), ref_path)
    verify_set(target, actual, subjects, (root / "SHA256SUMS").read_text())
    qualification._require_attested(subjects, ref_path)
    with tempfile.TemporaryDirectory() as tmp:
        proof = ref.resolve(source, target, Path(tmp))
    require(ref_path.read_bytes() == ref.catalog.json_bytes(proof), "stale or invalid backend reference")
    host_name = f"openasr-{target}-windows-x86_64-neutral.zip"
    require(subjects[host_name] == proof["neutral_sha256"][target], "host and reference differ")
    if full:
        # Re-hash every target download under the finalizer's mutation lock.
        gh.download_assets(tag, sorted(expected(target, actual) - {REFERENCE}), root, repository=REPO)
        for name in subjects:
            qualification._require_attested(subjects, root / name)


def probe(host_path):
    """Compare the native Windows build with the signed pack set before tagging."""
    version = tomllib.loads(Path("Cargo.toml").read_text())["workspace"]["package"]["version"]
    major, minor, patch = ref.version_tuple(version)
    upcoming = f"{major}.{minor}.{patch + 1}"
    target = upcoming if ref.policy(upcoming) else version
    row = ref.policy(target)
    pack_version = row["source"] if row else version
    abi = ref.metadata._read(host_path)
    ref.catalog.validate_v4_metadata(abi)
    packs = signed_packs(pack_version)
    # A fresh ABI release has no reuse row yet; still compare its staged packs
    # so a host ABI change cannot silently diverge from the signed catalog.
    # Unreleased versions without staged packs stay ungated.
    if not row and not packs:
        return
    if row:
        cells = {f"backend-pack-{p}-{t}.json" for p, t in map(qualification.artifact_cell, packs)}
        require(len(cells) == len(packs) and cells == set(release.backend_pack_names(release.load_matrix())),
                "incomplete source catalog")
    require(all(ref.catalog.host_abi_compatible(entry["host_abi"], abi)
                and entry["activation"] == {"state": "local-trial"}
                for entry in packs), "signed pack ABI or activation mismatch")
    print(f"Windows host {abi['fingerprint']} matches {len(packs)} signed packs from {pack_version}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["source", "matrix", "prepare", "verify", "final", "digest", "probe"])
    parser.add_argument("target")
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.operation == "probe":
        return probe(Path(args.target))
    target = args.target.removeprefix("v")
    ref.version_tuple(target)
    if args.operation == "digest":
        print(ref.inputs("HEAD", target, reviewed=True))
        return
    source = plan(target)
    if args.operation == "source":
        print(source or target)
    elif args.operation == "matrix":
        rows = json.load(sys.stdin)
        print(json.dumps(select(rows) if source else rows))
    elif args.operation == "prepare":
        require(source, "no reuse policy")
        host = Path(f"dist/openasr-{target}-windows-x86_64-neutral.zip")
        staged = {path.name for path in Path("dist").iterdir()}
        require(staged == (expected(target, staged) - {REFERENCE}) | {"SHA256SUMS"},
                "unexpected staged asset")
        with tempfile.TemporaryDirectory() as tmp:
            proof = ref.resolve(source, target, Path(tmp), host)
        with (Path("dist") / REFERENCE).open("xb") as out:
            out.write(ref.catalog.json_bytes(proof))
    else:
        require(source, "no reuse policy")
        if args.operation == "final":
            require(args.directory, "finalization requires a fresh target directory")
            args.directory.mkdir()
            verify(target, source, args.directory, full=True)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                verify(target, source, Path(tmp), full=False)


if __name__ == "__main__":
    main()
