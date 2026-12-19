"""Allow a signed, additive capability pack without republishing GPU releases."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path
import re
import subprocess
import tempfile

PAIR = ("catalog.public.json", "catalog.public.signature.json")


def check(previous, candidate, model):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model):
        raise ValueError("invalid model id")
    before, after = (json.loads(pair[0]) for pair in (previous, candidate))
    old, new = (json.loads(pair[1]) for pair in (previous, candidate))
    if new["catalog_epoch"] != old["catalog_epoch"] + 1:
        raise ValueError("expected the next signed epoch")
    existing = [row for row in before["models"] if row["id"] == model]
    added, = [row for row in after["models"] if row["id"] == model]
    if (added["kind"] != "capability-pack" or added["public"] is not True
            or added.get("aliases") or added.get("pull_alias")
            or added["hf_repo"] != "OpenASR/" + model
            or not re.fullmatch("[0-9a-f]{40}", added["hf_revision"])):
        raise ValueError("expected a public, pinned, unaliased capability pack")
    if existing:
        # Extending this pack must preserve all previous bytes and metadata.
        # Re-pin the existing FP16 URL to the new repository snapshot, then
        # download and verify BOTH files before allowing deployment.
        original, = existing
        if (model != "nemotron-3-diarization" or original.get("recommended_quant") != "fp16"
                or original.get("hf_revision") == added["hf_revision"]
                or [q["quant"] for q in original["quants"]] != ["fp16"]
                or [q["quant"] for q in added["quants"]] != ["fp16", "q8_0"]):
            raise ValueError("unexpected capability pack extension")
        fp16, q8 = added["quants"]
        if (q8.get("recommended") is not False or q8.get("suffix") != "q8"
                or q8.get("pull") != model + ":q8"
                or set(q8) != set(fp16) or q8["sha256"] == fp16["sha256"]):
            raise ValueError("expected a distinct optional Q8 pack")
        expected = dict(original, hf_revision=added["hf_revision"], quants=[
            dict(original["quants"][0], url=fp16["url"]), q8,
        ])
        if expected != added:
            raise ValueError("existing capability pack changed")
        after["models"][after["models"].index(added)] = original
    else:
        after["models"].remove(added)
    for obj in before, after:
        obj.pop("generated_at")
    if before != after:
        raise ValueError("existing catalog contents must be unchanged")

    if not added["quants"]:
        raise ValueError("missing quant")
    for row in added["quants"]:
        quant = row["quant"]
        filename = f"{model}-{quant}.oasr"
        url = f"https://huggingface.co/OpenASR/{model}/resolve/{added['hf_revision']}/{filename}"
        if (not re.fullmatch("[a-z0-9_]+", quant) or row["filename"] != filename
                or row["url"] != url or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
                or type(row["size_bytes"]) is not int or row["size_bytes"] <= 0):
            raise ValueError("invalid hosted quant")
    return added["quants"]


def download_quant(row, path):
    subprocess.run([
        "curl", "-q", "-fsSL", "--proto", "=https", "--retry", "3",
        "--max-time", "600", "--max-filesize", str(row["size_bytes"]),
        "-o", str(path), row["url"],
    ], check=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != row["size_bytes"] or digest != row["sha256"]:
        raise ValueError("hosted quant differs from signed metadata")


def read_pair(rev):
    return tuple(subprocess.check_output(
        ["git", "show", rev + ":model-registry/" + name]) for name in PAIR)


def previous_pair(candidate):
    # A single delivery-only repair may follow the signed addition. Do not
    # allow another release, catalog edit, or arbitrary intervening commit.
    parent = read_pair("HEAD^1")
    if parent != candidate:
        return parent
    allowed = {
        ".github/workflows/add-capability-pack.yml",
        ".github/workflows/deploy-catalog.yml",
        "tooling/release-manifest/model_addition.py",
        "tooling/release-manifest/model_addition_test.py",
        "tooling/release-manifest/README.md",
    }
    changed = subprocess.check_output([
        "git", "diff", "--no-renames", "--name-only", "-z", "HEAD^1", "HEAD",
    ]).decode().rstrip("\0").split("\0")
    # A further transport fix is valid only on the exact, reviewed
    # credential-forwarding repair. That commit pins the full ancestry.
    transport = {
        "scripts/deploy-catalog-edgeone.sh",
        "tooling/release-manifest/catalog_replicas_test.py",
    }
    if set(changed) & transport:
        if (not set(changed) <= (allowed | transport)
                or subprocess.check_output(["git", "rev-parse", "HEAD^1"]).strip()
                != b"ad2c3947b3ed24dad43cfac175beb1ed5020c479"
                or read_pair("HEAD^1^1") != candidate):
            raise ValueError("unexpected transport repair lineage")
        return read_pair("HEAD^1^1^1")
    if not set(changed) <= allowed:
        raise ValueError("only a model deployment repair may follow the signed addition")
    return read_pair("HEAD^1^1")


def verify(model, download):
    candidate = tuple((Path("model-registry") / name).read_bytes() for name in PAIR)
    previous = previous_pair(candidate)
    tool = "tooling/publish-model/scripts/check_catalog_consistency.py"
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / name for name in PAIR]
        for pair in previous, candidate:
            for path, data in zip(paths, pair):
                path.write_bytes(data)
            subprocess.run(["python3", tool, "--catalog-pair", *paths], check=True)
        rows = check(previous, candidate, model)
        if download:
            for row in rows:
                pack = Path(tmp) / "pack"
                download_quant(row, pack)
                if model == "nemotron-3-diarization":
                    import sys
                    sys.path.insert(0, str(Path(tool).resolve().parent))
                    from materialize_result_sidecars import validate_nemotron_header
                    validate_nemotron_header(pack, row["quant"])
        for host in ("catalog.openasr.org", "catalog.openasr.cn"):
            for path, name in zip(paths, PAIR):
                url = f"https://{host}/v1/{name.replace('.public', '')}"
                status = subprocess.check_output([
                    "curl", "-q", "-fsS", "--retry", "3", "--max-time", "30",
                    "-H", "Cache-Control: no-cache", "-o", str(path), "-w", "%{http_code}",
                    f"{url}?addition={secrets.token_hex(12)}",
                ])
                if status != b"200":
                    raise ValueError(f"{host} returned HTTP {status!r}")
            live = tuple(path.read_bytes() for path in paths)
            if live not in (previous, candidate):
                raise ValueError(f"{host} does not serve an approved pair")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    verify(args.model, args.download)
