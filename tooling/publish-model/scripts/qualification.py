"""Check measured pack results before publication and on public catalog changes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

from _pathlib_helpers import repo_root

ROOT = repo_root(Path(__file__).parent)
REQUIRED = {
    "macos/cpu",
    "macos/metal",
    "linux/cpu",
    "linux/cuda",
    "linux/vulkan",
    "windows/cpu",
    "windows/vulkan",
    "windows/hip",
    "windows/cuda",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate key: {key}")
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def number(value, *, positive=False):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def digest(value):
    return (
        isinstance(value, str)
        and re.fullmatch("[0-9a-f]{64}", value)
        and len(set(value)) > 1
    )


def check_backend_support(model, inventory):
    # Capability packs can use a dedicated executor outside the ASR registry.
    # They still require the same measured platform coverage.
    rows = [
        r for r in inventory["families"] if r["catalog_family_id"] == model["family"]
    ]
    if not rows and model["kind"] == "capability-pack":
        return
    require(len(rows) == 1, f"missing or ambiguous native family: {model['family']}")
    caps = rows[0]["execution"]["execution_capabilities"]
    providers = {
        r["provider"]
        for r in caps["providers"]
        if r.get("full_device") is True or r.get("hybrid") is True
    }
    expected = {k.split("/")[1] for k in REQUIRED} - {"cpu"}
    require(
        caps["cpu"] is True and providers == expected,
        f"CPU and native GPU support required, found {sorted(providers)}",
    )


def check_candidate(model, root=ROOT):
    name = model["id"]
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name), "invalid model id")
    check_backend_support(model, read(root / "tooling/model-family-inventory.v1.json"))
    result = read(root / "tooling/publish-model/qualification" / f"{name}.json")
    for key in ("id", "family", "kind", "hf_revision"):
        require(model[key] and model[key] == result[key], f"{name}: mismatched {key}")
    require(
        re.fullmatch("[0-9a-f]{40}", model["hf_revision"]), "unfixed model revision"
    )
    case = result["case"]
    require(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", case), "invalid regression case"
    )
    require(
        case in (name, model["family"]),
        "regression case must identify this model or family",
    )
    golden = root / "tooling/family-regression/goldens" / case / "golden.txt"
    data = golden.read_bytes()
    require(
        data.strip() and hashlib.sha256(data).hexdigest() == result["golden_sha256"],
        f"{name}: missing or changed golden",
    )
    packs = model["quants"]
    require(
        packs
        and len(packs) == len(result["quants"])
        and {p["quant"] for p in packs} == set(result["quants"]),
        "quant set mismatch",
    )
    logs = set()
    for pack in packs:
        label = f"{name}/{pack['quant']}"
        measured = result["quants"][pack["quant"]]
        sha = pack["sha256"]
        require(
            digest(sha) and measured["sha256"] == sha, f"{label}: pack digest mismatch"
        )
        runs = measured["runs"]
        require(
            set(runs) == REQUIRED,
            f"{label}: missing {sorted(REQUIRED - set(runs))} or extra lanes",
        )
        for lane, run in runs.items():
            where = f"{label}/{lane}"
            require(
                isinstance(run["device"], str) and run["device"].strip(),
                f"{where}: missing device",
            )
            require(run["log_sha256"] not in logs, f"{where}: reused measurement log")
            logs.add(run["log_sha256"])
            require(
                run["backend"] == lane.split("/")[1] and run["fallback"] is False,
                f"{where}: backend mismatch or fallback",
            )
            require(
                run["golden_match"] is True and run["real_weights"] is True,
                f"{where}: missing real-weight parity",
            )
            if run["backend"] != "cpu":
                require(
                    number(run["utilization_pct"], positive=True)
                    and run["utilization_pct"] <= 100,
                    f"{where}: missing GPU utilization",
                )
            require(
                number(run["peak_bytes"], positive=True)
                and number(run["rtf"], positive=True)
                and digest(run["log_sha256"]),
                f"{where}: invalid measurement or log digest",
            )
        # Lower is better. Extra task-specific metrics use the same comparison.
        comparison_run = runs[measured["comparison_lane"]]
        require(
            isinstance(measured["peer"], str) and measured["peer"].strip(),
            f"{label}: missing peer",
        )
        comparisons = measured["comparison"]
        require(
            {"quality_error", "rtf", "peak_bytes"} <= set(comparisons),
            f"{label}: missing peer measurements",
        )
        for metric, pair in comparisons.items():
            observed, limit = comparison_run[metric], pair["limit"]
            require(
                number(observed, positive=metric in ("rtf", "peak_bytes"))
                and number(limit)
                and observed <= limit,
                f"{label}: {metric} exceeds limit",
            )


def public_models(catalog):
    models = {}
    for m in catalog["models"]:
        if m.get("public") is True:
            require(m["id"] not in models, "duplicate public model")
            models[m["id"]] = m
    return models


def identity(model):
    # Display text and sorting do not change the artifact being qualified.
    return {
        k: model.get(k)
        for k in (
            "id",
            "family",
            "kind",
            "capability",
            "hf_repo",
            "hf_revision",
            "quants",
            "upstream_base_revision",
            "upstream_gguf_revision",
        )
    }


def check_delta(previous, current, root=ROOT):
    prior = public_models(previous)
    for name, model in public_models(current).items():
        receipt = root / "tooling/publish-model/qualification" / f"{name}.json"
        if receipt.exists() or identity(model) != identity(prior.get(name, {})):
            check_candidate(model, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, default=ROOT / "model-registry/catalog.json"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--previous", type=Path, help="base catalog for CI")
    group.add_argument("--model", help="publish model id, including a staged candidate")
    args = parser.parse_args()
    try:
        if args.previous:
            check_delta(read(args.previous), read(args.catalog))
        else:
            import _manifest

            entry = _manifest.load_publish_catalog().get(args.model)
            require(entry is not None, f"{args.model}: no publishing inputs")
            candidate = _manifest.build_catalog_model(
                args.model, entry, _manifest.parse_args([args.model])
            )
            check_candidate(candidate)
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        OSError,
    ) as exc:
        parser.exit(1, f"Qualification incomplete: {exc}\n")
    print("Qualification evidence checks passed")


if __name__ == "__main__":
    main()
