#!/usr/bin/env python3
"""Dependency-aware verification scope and shared Primary/Reviewer contract.

Inspects changed files against the live `crates/openasr-core/src` import graph
(with a fail-closed fallback for offline/file-list invocations) to emit a single
machine-readable `openasr.modelbench.verification_contract.v1` JSON document
shared by both the primary implementing agent and independent final review.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import re
import subprocess
from typing import Any


SCHEMA_VERSION = "openasr.modelbench.verification_contract.v1"

# Representative modelbench IDs for known internal `models/<family>` directories.
# Unknown/unmapped families fall back to their directory name rather than being dropped.
FAMILY_TO_MODEL_ID: dict[str, str] = {
    "canary": "canary",
    "qwen": "qwen3-asr-0.6b",
    "funasr_nano": "funasr-nano",
    "parakeet_tdt": "parakeet-tdt-0.6b-v3",
    "parakeet_ctc": "parakeet-ctc-0.6b",
    "cohere": "cohere-transcribe-03-2026",
    "cohere_v2": "cohere-transcribe-nano",
    "whisper": "whisper-base",
    "moonshine": "moonshine-base",
    "firered_aed": "firered-aed",
    "firered_llm": "firered-llm",
    "firered_punc": "firered-punc",
    "moss_transcribe_diarize": "moss-transcribe-diarize",
    "granite_speech": "granite-speech",
    "dolphin": "dolphin",
    "sensevoice": "sensevoice",
    "mimo_asr": "mimo-asr",
    "nemotron_streaming": "nemotron-streaming",
    "xasr_zipformer": "xasr-zipformer",
    "wav2vec2_ctc": "wav2vec2-ctc",
    "s2t": "s2t",
    "pyannote": "pyannote",
}

# Model directories under `crates/openasr-core/src/models/` that are shared
# infrastructure or cross-family helpers rather than standalone model families.
SHARED_MODEL_INFRA_DIRS: set[str] = {
    "native_execution_services",
    "audio_frontend",
    "request_execution_receipt",
    "fastconformer",
}


def _normalize_rel_path(raw: str) -> str:
    norm = raw.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _module(path: Path) -> str:
    parts = path.with_suffix("").parts
    return "::".join(parts[:-1] if parts[-1] == "mod" else parts)


def _use_paths(tree: str):
    """Flatten only Rust use trees, including nested groups and renamed re-exports."""
    stack = []
    prefix = item = ""
    for token in re.split(r"([{},])", tree + ","):
        if token == "{":
            stack.append(prefix)
            prefix += item
        elif token in (",", "}"):
            if item:
                name, _, alias = item.partition(" as ")
                yield (prefix + name).removesuffix("::self"), alias
            if token == "}":
                prefix = stack.pop()
        else:
            item = token.strip()


def _imports(code: str):
    for tree in re.findall(r"\buse\s+([^;]+);", code):
        for name, alias in _use_paths(" ".join(tree.split())):
            yield alias or name.split("::")[-1], name


def _references(code: str, module: str) -> set[str]:
    code = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', ' ', code, flags=re.S)
    code = re.sub(r"\s*::\s*", "::", code)
    imports = list(_imports(code))
    aliases = dict(imports)
    paths = {name for _, name in imports}
    paths.update(re.findall(r"\b\w+(?:::\w+)+", re.sub(r"\buse\s+[^;]+;", "", code)))
    refs = set()
    for path in paths:
        head, sep, rest = path.removeprefix("self::").partition("::")
        if head not in {"crate", "self", "super"}:
            path = aliases.get(head, head) + sep + rest
        if path.startswith("crate::"):
            refs.add(path[7:])
        elif path.startswith(("super::", "self::")):
            parts = module.split("::")
            while path.startswith("super::"):
                parts = parts[:-1]
                path = path[7:]
            refs.add("::".join([*parts, path.removeprefix("self::")]))
        elif path.startswith(("models::", "nn::", "runtime::", "pack::")):
            refs.add(path)
        else:
            refs.add(f"{module}::{path}")
    return refs


def git_changed_files(repo: Path, base_ref: str, *, include_worktree: bool = True) -> list[str]:
    """Collect changed paths relative to `repo` between `base_ref` and current state.

    Uses `--no-renames` and `-c core.quotepath=false` so renames report both source and
    destination paths instead of dropping the original shared path.
    """
    changed: set[str] = set()
    base_git = ["git", "-C", str(repo), "-c", "core.quotepath=false"]
    diff_cmds = [[*base_git, "diff", "--no-renames", "--name-only", f"{base_ref}...HEAD"]]
    if include_worktree:
        diff_cmds.append([*base_git, "diff", "--no-renames", "--name-only", "HEAD"])
        diff_cmds.append([*base_git, "ls-files", "--others", "--exclude-standard"])
    for cmd in diff_cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"git command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
            )
        for line in proc.stdout.splitlines():
            norm = _normalize_rel_path(line)
            if norm:
                changed.add(norm)
    return sorted(changed)


def scan_repo_dependency_graph(repo: Path) -> dict[str, Any]:
    """Scan `crates/openasr-core/src` for actual Rust reverse dependencies."""
    core_src = repo / "crates" / "openasr-core" / "src"
    nn_root = core_src / "nn"
    models_root = core_src / "models"
    if not (nn_root.is_dir() and models_root.is_dir()):
        return {
            "source": "fallback",
            "reverse": {},
            "shared": set(),
            "active_session_families": set(FAMILY_TO_MODEL_ID),
            "known_model_dirs": set(FAMILY_TO_MODEL_ID),
        }

    inventory = repo / "tooling/model-family-inventory.v1.json"
    if inventory.exists():
        rows = json.loads(inventory.read_text(encoding="utf-8"))["families"]
        families = {row["module_slug"] for row in rows}
        # Auxiliary packs have no ASR architecture descriptor.
        families.update({"firered_punc", "pyannote"})
    else:
        families = {p.name for p in models_root.iterdir() if p.is_dir()} - SHARED_MODEL_INFRA_DIRS
    model_dirs = families | {"fastconformer"}
    files = {p: _module(p.relative_to(core_src)) for p in core_src.rglob("*.rs")}
    shared = {m for m in files.values() if m.split("::")[0] in {"nn", "runtime", "pack"}}
    reverse: dict[str, set[str]] = {}
    # Resolve exports from the models facade without treating dispatch as a family.
    facade = {}
    for path in (core_src / "models.rs", models_root / "mod.rs"):
        if path.exists():
            for alias, name in _imports(path.read_text(encoding="utf-8")):
                local = name.removeprefix("crate::models::").removeprefix("self::")
                facade[alias] = local.split("::")[0]
    active = set()
    for p, module in files.items():
        parts = module.split("::")
        owner = parts[1] if len(parts) > 1 and parts[0] == "models" else None
        caller = module if module in shared else "*"
        if owner in model_dirs:
            caller = owner
        for ref in _references(p.read_text(encoding="utf-8"), module):
            if ref.startswith("models::"):
                target = ref.split("::")[1]
                target = facade.get(target, target)
                if owner in families and ref.startswith("models::native_execution_services::session"):
                    active.add(owner)
                if target in model_dirs and caller != "*" and target != caller:
                    reverse.setdefault(target, set()).add(caller)
                continue
            # Resolve a symbol to its deepest source module. A re-export thus links
            # the defining file to the facade, then to callers of that facade.
            if not ref.startswith(("nn::", "runtime::", "pack::")):
                continue
            while ref not in shared and "::" in ref:
                ref = ref.rsplit("::", 1)[0]
            if ref in shared and ref != caller:
                reverse.setdefault(ref, set()).add(caller)
    return {
        "source": "repo_scan",
        "reverse": reverse,
        "shared": shared,
        "active_session_families": active or families,
        "known_model_dirs": families,
    }


def _transitive_closure(seeds: set[str], rev_graph: dict[str, set[str]]) -> set[str]:
    visited = set(seeds)
    queue = deque(seeds)
    while queue:
        cur = queue.popleft()
        for nxt in rev_graph.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _is_docs_or_tooling_only(path: str) -> bool:
    if path.endswith(".md"):
        return True
    for prefix in (
        "docs/",
        "tooling/modelbench/",
        ".github/",
        "fixtures/",
    ):
        if path.startswith(prefix):
            return True
    if path == "crates/openasr-core/examples/perf_gate_probe.rs":
        return True
    return False


def _family_to_model_id(family: str) -> str:
    return FAMILY_TO_MODEL_ID.get(family, family)


def build_verification_contract(
    changed_files: list[str],
    *,
    repo: Path | None = None,
    base_ref: str | None = None,
    explicit_target_models: list[str] | None = None,
) -> dict[str, Any]:
    """Classify changed files and emit the shared Primary Agent + Reviewer contract."""
    graph = scan_repo_dependency_graph(repo) if repo is not None else scan_repo_dependency_graph(Path("/nonexistent"))
    reverse: dict[str, set[str]] = graph["reverse"]
    active_session_fams: set[str] = graph["active_session_families"]
    known_model_dirs: set[str] = graph["known_model_dirs"]

    normalized_files = sorted({_normalize_rel_path(f) for f in changed_files if _normalize_rel_path(f)})
    classifications: dict[str, str] = {}
    target_families: set[str] = set()
    affected_cross_families: set[str] = set()
    triggering_files: list[str] = []
    global_shared_triggered = False

    for path in normalized_files:
        if _is_docs_or_tooling_only(path):
            classifications[path] = "docs_or_tooling_only"
            continue

        shared = re.match(r"^crates/openasr-core/src/((?:nn|runtime|pack)/.+\.rs)$", path)
        if shared:
            module = _module(Path(shared[1]))
            root, _, name = module.partition("::")
            classifications[path] = f"shared_{root}:{name or 'mod'}"
            triggering_files.append(path)
            callers = _transitive_closure({module}, reverse)
            expanded = callers & known_model_dirs
            if not name or module not in graph["shared"] or "*" in callers or not expanded:
                global_shared_triggered = True
            affected_cross_families.update(expanded)
            continue

        # Model directory under crates/openasr-core/src/models/<dir>/...
        mod_dir_match = re.match(r"^crates/openasr-core/src/models/([a-z0-9_]+)/", path)
        if mod_dir_match:
            mod_dir = mod_dir_match.group(1)
            if mod_dir == "fastconformer":
                classifications[path] = "shared_model_helper:fastconformer"
                triggering_files.append(path)
                expanded = _transitive_closure({mod_dir}, reverse) & known_model_dirs
                if not expanded:
                    global_shared_triggered = True
                affected_cross_families.update(expanded)
            elif mod_dir in SHARED_MODEL_INFRA_DIRS:
                classifications[path] = f"shared_runtime:{mod_dir}"
                triggering_files.append(path)
                global_shared_triggered = True
            elif mod_dir in known_model_dirs:
                target_families.add(mod_dir)
                if graph["source"] == "fallback":
                    global_shared_triggered = True
                    triggering_files.append(path)
                    classifications[path] = f"unverified_model_family:{mod_dir}"
                    continue
                rev_deps = (_transitive_closure({mod_dir}, reverse) & known_model_dirs) - {mod_dir}
                if rev_deps:
                    classifications[path] = f"model_family_with_dependents:{mod_dir}"
                    triggering_files.append(path)
                    affected_cross_families.update(rev_deps)
                else:
                    classifications[path] = f"isolated_model_family:{mod_dir}"
            else:
                classifications[path] = f"shared_unknown:{mod_dir}"
                triggering_files.append(path)
                global_shared_triggered = True
            continue

        # Top-level files under crates/openasr-core/src/models/*.rs
        if path.startswith("crates/openasr-core/src/models/"):
            stem = Path(path).stem
            if stem == "parakeet_runtime_memory":
                classifications[path] = "shared_model_helper:parakeet_runtime_memory"
                triggering_files.append(path)
                affected_cross_families.update({"parakeet_tdt", "parakeet_ctc"})
            else:
                classifications[path] = f"shared_runtime:models/{stem}"
                triggering_files.append(path)
                global_shared_triggered = True
            continue

        # Shared core runtime, toolchain/cargo config, manifests, build scripts, or unknown core source (fail-closed).
        if (
            path.startswith("crates/openasr-core/src/")
            or path in (
                "Cargo.toml",
                "Cargo.lock",
                "rust-toolchain.toml",
                ".cargo/config.toml",
                "crates/openasr-core/Cargo.toml",
                "crates/openasr-core/build.rs",
            )
            or path.startswith("crates/openasr-core/third_party/")
        ):
            classifications[path] = "shared_runtime"
            triggering_files.append(path)
            global_shared_triggered = True
            continue

        if path.endswith(".rs"):
            classifications[path] = "other_rust_source"
        else:
            classifications[path] = "non_core_asset"

    if global_shared_triggered:
        affected_cross_families.update(known_model_dirs)

    explicit_targets = set(explicit_target_models or [])
    for fam, mid in FAMILY_TO_MODEL_ID.items():
        if mid in explicit_targets:
            target_families.add(fam)

    cross_only_families = sorted(affected_cross_families - target_families)
    cross_perf_families = [f for f in cross_only_families if f in active_session_fams]
    cross_perf_models = sorted({_family_to_model_id(f) for f in cross_perf_families} - explicit_targets)
    unit_conformance_families = sorted(set(cross_only_families) - set(cross_perf_families))
    target_models = sorted(explicit_targets | {_family_to_model_id(f) for f in target_families})

    if cross_perf_models:
        protection_status = "REQUIRED"
        protection_reason = (
            "changed files touch shared runtime, shared nn, or cross-imported model modules "
            f"affecting active protected model(s): {', '.join(cross_perf_models)}"
        )
    elif unit_conformance_families:
        protection_status = "UNIT_CONFORMANCE_ONLY"
        protection_reason = (
            "no active SessionPool peer model is affected, but dependent family unit/conformance "
            f"checks remain required for: {', '.join(unit_conformance_families)}"
        )
    else:
        protection_status = "SKIPPED"
        if not normalized_files:
            protection_reason = "no changed files detected"
        elif all(v == "docs_or_tooling_only" for v in classifications.values()):
            protection_reason = "only docs or modelbench tooling files changed"
        elif triggering_files:
            protection_reason = (
                "shared files changed, but every affected model family is already covered "
                "by the target ship gate"
            )
        else:
            protection_reason = (
                "changed files are isolated to target model family/docs without modifying "
                "shared runtime, shared nn, or modules imported by other families"
            )

    return {
        "schema": SCHEMA_VERSION,
        "dependency_graph_source": graph["source"],
        "base_ref": base_ref,
        "changed_files": normalized_files,
        "classifications": classifications,
        "target_families": sorted(target_families),
        "target_models": target_models,
        "cross_model_protection": {
            "status": protection_status,
            "models": cross_perf_models,
            "unit_conformance_families": unit_conformance_families,
            "triggering_files": sorted(set(triggering_files)),
            "reason": protection_reason,
            "reviewer_binding": (
                "Shared contract for primary agent and independent reviewer: when status is "
                "SKIPPED or UNIT_CONFORMANCE_ONLY, do NOT run or demand cross-model perf-gate "
                "waves on unaffected families (unless firsthand audit proves this contract is "
                "stale or missed a real dependency)."
            ),
        },
        "rss_split": {
            "required_for_ship": bool(target_models),
            "independent_cold_peak": True,
            "post_warmup_reset_warm_peak": True,
        },
        "default_budgets_and_stop_rules": {
            "default_max_concurrent_cycles": 48,
            "concurrent_cycles_exception_rule": (
                "Default ceiling is 48 cycles; exceeding 48 cycles should document an explicit "
                "new diagnostic hypothesis (--retest-hypothesis)."
            ),
            "max_retests_without_new_hypothesis": 1,
            "aa_calibration_on_zero_speedup_breach": (
                "Run or supply same-scenario A/A calibration (--aa-calibrate / --aa-report) "
                "before expanding waves or reverting shared changes."
            ),
            "inconclusive_within_aa_noise_action": (
                "Record INCONCLUSIVE_WITHIN_AA_NOISE with raw data and stop expanding waves "
                "unless a new testable hypothesis is stated."
            ),
            "mac_full_suite_policy": (
                "Default once on the frozen final candidate; reruns permitted on real failures "
                "or substantive final code changes."
            ),
            "exploration_checkpoint_minutes": 20,
            "max_single_remote_wait_minutes": 25,
            "prefer_builtin_perf_gate_over_ad_hoc_scripts": True,
            "pre_review_checklist": [
                "gpu_cpu_pool_isolation",
                "verified_precision_gating",
                "failed_owner_sync_join_before_permit_release",
                "preflight_tokenizer_memory_accounting",
            ],
        },
    }


def format_scope_summary(contract: dict[str, Any]) -> str:
    prot = contract["cross_model_protection"]
    lines = [
        f"perf-gate scope ({contract['dependency_graph_source']}) "
        f"files={len(contract['changed_files'])} "
        f"targets={','.join(contract['target_models']) or 'none'} "
        f"cross_model_protection={prot['status']}"
    ]
    if prot["models"]:
        lines.append(f"  protected_models: {', '.join(prot['models'])}")
    if prot["unit_conformance_families"]:
        lines.append(f"  unit_conformance_families: {', '.join(prot['unit_conformance_families'])}")
    if prot["triggering_files"]:
        lines.append(f"  triggering_files: {', '.join(prot['triggering_files'])}")
    lines.append(f"  reason: {prot['reason']}")
    return "\n".join(lines)
