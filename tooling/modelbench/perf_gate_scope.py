#!/usr/bin/env python3
"""Dependency-aware verification scope and shared Primary/Reviewer contract.

Inspects changed files against the live `crates/openasr-core/src` import graph
(with a fail-closed fallback for offline/file-list invocations) to emit a single
machine-readable `openasr.modelbench.verification_contract.v1` JSON document
shared by both the primary implementing agent and independent final review.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import re
import subprocess
from typing import Any


SCHEMA_VERSION = "openasr.modelbench.verification_contract.v1"

# Representative modelbench IDs for known internal `models/<family>` directories.
# Unknown/unmapped families fall back to their directory name rather than being dropped.
FAMILY_TO_MODEL_ID: dict[str, str] = {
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
    "fastconformer",
}

# Offline fallback dependency edges used only when no repo checkout is provided.
FALLBACK_NN_INTERNAL_DEPS: dict[str, set[str]] = {
    "decoder": {"attn", "ffn", "half", "norm"},
    "encoder": {"attn", "ffn", "norm"},
    "wav2vec2": {"attn", "norm"},
}

FALLBACK_NN_TO_FAMILIES: dict[str, set[str]] = {
    "attn": {"dolphin", "firered_aed", "firered_punc", "whisper"},
    "conv": {"cohere", "fastconformer", "firered_aed", "mimo_asr", "moss_transcribe_diarize", "qwen", "whisper"},
    "decoder": {
        "cohere",
        "cohere_v2",
        "firered_aed",
        "firered_llm",
        "funasr_nano",
        "granite_speech",
        "mimo_asr",
        "moonshine",
        "moss_transcribe_diarize",
        "qwen",
        "s2t",
        "whisper",
    },
    "encoder": {"cohere", "fastconformer", "firered_aed", "funasr_nano", "moss_transcribe_diarize", "qwen", "s2t", "sensevoice"},
    "ffn": {"cohere", "dolphin", "firered_aed", "firered_punc", "funasr_nano", "granite_speech", "moss_transcribe_diarize", "qwen", "s2t"},
    "half": {"cohere", "dolphin", "fastconformer", "funasr_nano", "granite_speech", "moonshine", "qwen", "s2t", "sensevoice", "wav2vec2_ctc", "whisper"},
    "norm": {"cohere", "cohere_v2", "dolphin", "firered_aed", "firered_punc", "funasr_nano", "granite_speech", "mimo_asr", "moss_transcribe_diarize", "s2t", "sensevoice", "wav2vec2_ctc", "whisper"},
    "wav2vec2": {"wav2vec2_ctc"},
}

FALLBACK_FAMILY_REVERSE_DEPS: dict[str, set[str]] = {
    "fastconformer": {"parakeet_ctc", "parakeet_tdt"},
    "cohere": {"cohere_v2"},
    "firered_aed": {"firered_llm"},
    "parakeet_ctc": {"parakeet_tdt"},
    "qwen": {"firered_llm", "firered_punc", "funasr_nano", "mimo_asr", "moss_transcribe_diarize"},
    "sensevoice": {"funasr_nano"},
    "whisper": {"moss_transcribe_diarize"},
}

FALLBACK_ACTIVE_SESSION_FAMILIES: set[str] = {"qwen", "funasr_nano", "parakeet_tdt"}


def _normalize_rel_path(raw: str) -> str:
    norm = raw.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _strip_rust_line_comments(text: str) -> str:
    """Remove `//` comments so doc-comment mentions do not create fake code edges."""
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def _extract_module_refs(code: str, prefix_regex: str) -> set[str]:
    """Extract both single (`prefix::foo`) and grouped (`prefix::{foo, bar::baz}`) refs."""
    refs: set[str] = set()
    for m in re.finditer(rf"(?:{prefix_regex})::([a-z0-9_]+)", code):
        refs.add(m.group(1))
    for m in re.finditer(rf"(?:{prefix_regex})::\{{([^}}]+)\}}", code):
        for item in m.group(1).split(","):
            token = item.strip()
            if not token:
                continue
            head = token.split("::", 1)[0].split(" as ", 1)[0].strip()
            if re.fullmatch(r"[a-z0-9_]+", head) and head != "self":
                refs.add(head)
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
            "nn_reverse_deps": _invert_map(FALLBACK_NN_INTERNAL_DEPS),
            "nn_to_families": {k: set(v) for k, v in FALLBACK_NN_TO_FAMILIES.items()},
            "nn_has_non_family_caller": set(),
            "family_reverse_deps": {k: set(v) for k, v in FALLBACK_FAMILY_REVERSE_DEPS.items()},
            "active_session_families": set(FALLBACK_ACTIVE_SESSION_FAMILIES),
            "known_model_dirs": set(FAMILY_TO_MODEL_ID) | SHARED_MODEL_INFRA_DIRS,
        }

    nn_internal_forward: dict[str, set[str]] = {}
    for p in sorted(nn_root.glob("*.rs")):
        mod = p.stem
        code = _strip_rust_line_comments(p.read_text(encoding="utf-8", errors="replace"))
        refs = _extract_module_refs(code, r"super|crate::nn") - {mod}
        nn_internal_forward[mod] = refs

    model_dirs = {p.name for p in models_root.iterdir() if p.is_dir()}
    nn_to_families: dict[str, set[str]] = {}
    nn_has_non_family_caller: set[str] = set()
    family_reverse_deps: dict[str, set[str]] = {}
    active_session_families: set[str] = set()

    for p in core_src.rglob("*.rs"):
        rel = p.relative_to(core_src)
        if rel.parts[0] == "nn":
            continue
        code = _strip_rust_line_comments(p.read_text(encoding="utf-8", errors="replace"))
        nn_refs = _extract_module_refs(code, r"crate::nn")

        if rel.parts[0] == "models" and len(rel.parts) >= 3:
            src_dir = rel.parts[1]
            for mod in nn_refs:
                nn_to_families.setdefault(mod, set()).add(src_dir)
            if src_dir not in SHARED_MODEL_INFRA_DIRS and "native_execution_services::session" in code:
                active_session_families.add(src_dir)
            imported_models = _extract_module_refs(code, r"crate::models|models|super")
            for target_dir in imported_models & model_dirs:
                if target_dir == src_dir or target_dir in ("native_execution_services", "audio_frontend"):
                    continue
                family_reverse_deps.setdefault(target_dir, set()).add(src_dir)
        else:
            # Top-level models/*.rs or non-models modules (e.g. diarize/) using crate::nn::*
            for mod in nn_refs:
                nn_has_non_family_caller.add(mod)

    return {
        "source": "repo_scan",
        "nn_reverse_deps": _invert_map(nn_internal_forward),
        "nn_to_families": nn_to_families,
        "nn_has_non_family_caller": nn_has_non_family_caller,
        "family_reverse_deps": family_reverse_deps,
        "active_session_families": active_session_families or set(FALLBACK_ACTIVE_SESSION_FAMILIES),
        "known_model_dirs": model_dirs,
    }


def _invert_map(forward: dict[str, set[str]]) -> dict[str, set[str]]:
    rev: dict[str, set[str]] = {}
    for src, targets in forward.items():
        for dst in targets:
            rev.setdefault(dst, set()).add(src)
    return rev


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
    nn_rev: dict[str, set[str]] = graph["nn_reverse_deps"]
    nn_to_fams: dict[str, set[str]] = graph["nn_to_families"]
    nn_non_family: set[str] = graph["nn_has_non_family_caller"]
    fam_rev: dict[str, set[str]] = graph["family_reverse_deps"]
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

        # Shared nn/ compute module (fail-closed if unknown/unreferenced or used outside models/).
        nn_match = re.match(r"^crates/openasr-core/src/nn/([a-z0-9_]+)\.rs$", path)
        if nn_match:
            nn_mod = nn_match.group(1)
            classifications[path] = f"shared_nn:{nn_mod}"
            triggering_files.append(path)
            if nn_mod == "mod":
                global_shared_triggered = True
            else:
                impacted_nn = _transitive_closure({nn_mod}, nn_rev)
                direct_fams: set[str] = set()
                for mod in impacted_nn:
                    direct_fams.update(nn_to_fams.get(mod, ()))
                expanded = _transitive_closure(direct_fams, fam_rev) - SHARED_MODEL_INFRA_DIRS
                if (impacted_nn & nn_non_family) or not expanded:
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
                expanded = _transitive_closure({"fastconformer"}, fam_rev) - SHARED_MODEL_INFRA_DIRS
                affected_cross_families.update(expanded)
            elif mod_dir in ("native_execution_services", "audio_frontend"):
                classifications[path] = f"shared_runtime:{mod_dir}"
                triggering_files.append(path)
                global_shared_triggered = True
            elif mod_dir in known_model_dirs:
                target_families.add(mod_dir)
                rev_deps = _transitive_closure({mod_dir}, fam_rev) - {mod_dir} - SHARED_MODEL_INFRA_DIRS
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
        affected_cross_families.update(active_session_fams)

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
