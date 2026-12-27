#!/usr/bin/env python3
"""Standardized fast and ship performance + cancellation + concurrency gates.

Runs `perf_gate_probe` (or a compatible JSONL probe) in isolated processes with
request-level thread budgets (never `OPENASR_GGML_CPU_THREADS`), interleaved
AB/BA/AB ordering, optional competitor peer comparison, and product-boundary
verdict checks. Standard library only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any


THREAD_ENV_VAR = "OPENASR_GGML_CPU_THREADS"
CLEAN_DIAGNOSTIC_ENV_VARS = (
    "OPENASR_TIMING",
    "OPENASR_GGML_BACKEND",
    "OPENASR_GGML_USE_SCHEDULER",
    "OPENASR_QWEN_ENCODER_PROFILE",
    "OPENASR_QWEN_DECODE_PROFILE",
    "OPENASR_COHERE_DEBUG_TIMINGS",
    "OPENASR_FIRERED_LLM_PROFILE",
    "OPENASR_XASR_PROFILE",
)


@dataclass(frozen=True)
class GateBudgets:
    serial_cancel_abs_ms: float = 30.0
    serial_cancel_delta_ms: float = 5.0
    serial_cancel_tail_abs_ms: float = 100.0
    serial_cancel_tail_delta_ms: float = 25.0
    conc_cancel_abs_ms: float = 50.0
    conc_cancel_delta_ms: float = 10.0
    conc_normal_max_reg_pct: float = 10.0
    mem_tradeoff_min_speedup_pct: float = 10.0
    mem_tradeoff_abs_mib: float = 25.0
    mem_tradeoff_rel_pct: float = 3.0
    mem_strict_abs_mib: float = 10.0
    allow_q8_bounded: bool = False
    q8_max_wer_delta_abs: float = 0.0
    q8_max_cer_delta_abs: float = 0.0


def normalize_text(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^\w\s]", " ", lowered, flags=re.UNICODE)
    return " ".join(cleaned.split())


def text_units(text: str, lang: str = "en") -> list[str]:
    norm = normalize_text(text)
    if lang.lower().startswith(("zh", "cmn", "ja", "yue")):
        return list(norm.replace(" ", ""))
    return norm.split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def parse_topology(raw: str) -> tuple[str, str | None]:
    raw = raw.strip()
    if raw == "unpinned":
        return ("unpinned", None)
    if raw.startswith("pinned:"):
        cpuset = raw.split(":", 1)[1].strip()
        if not cpuset:
            raise ValueError(f"empty cpuset in topology '{raw}'")
        return (raw, cpuset)
    raise ValueError(f"invalid topology '{raw}' (expected 'unpinned' or 'pinned:<cpuset>')")


def count_cpuset_cpus(cpuset: str) -> int:
    """Count logical CPUs specified in a Linux taskset cpuset expression (e.g. '0-7,10')."""
    cpus: set[int] = set()
    for token in cpuset.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            range_part, *stride_parts = token.split(":", 1)
            lo_s, hi_s = range_part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            stride = int(stride_parts[0]) if stride_parts else 1
            if hi < lo or stride < 1:
                raise ValueError(f"invalid cpuset range '{token}' in '{cpuset}'")
            cpus.update(range(lo, hi + 1, stride))
        else:
            cpus.add(int(token))
    if not cpus:
        raise ValueError(f"empty cpuset '{cpuset}'")
    return len(cpus)


def resolve_peer_threads(threads: int, cpuset: str | None) -> int:
    if threads > 0:
        return threads
    if cpuset is not None:
        return count_cpuset_cpus(cpuset)
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = os.sched_getaffinity(0)
            if affinity:
                return len(affinity)
        except OSError:
            pass
    return os.cpu_count() or 8


def wrap_topology_cmd(argv: list[str], cpuset: str | None) -> list[str]:
    if cpuset is None:
        return list(argv)
    if platform.system() != "Linux":
        raise RuntimeError(f"CPU pinning ('pinned:{cpuset}') requires Linux taskset")
    return ["taskset", "-c", cpuset, *argv]


def check_thread_env_guard(env: dict[str, str], allow_override: bool) -> None:
    if not allow_override and env.get(THREAD_ENV_VAR):
        raise ValueError(
            f"{THREAD_ENV_VAR} is set in the environment; unset it and pass request-level "
            "--budgets instead (or pass --allow-env-thread-override for explicit override tests)"
        )


def parse_jsonl_events(stdout: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    service: dict[str, Any] = {}
    runs: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"malformed probe JSON line: {line[:120]}") from exc
        if obj.get("event") == "service":
            service = obj
        elif obj.get("event") == "run":
            runs.append(obj)
    if not runs:
        raise RuntimeError("probe emitted no run events")
    return service, runs


def run_probe_process(
    probe_bin: str,
    *,
    model: str,
    pack: str,
    wavs: list[str],
    mode: str,
    threads: int,
    backend: str,
    controlled: bool,
    language: str | None,
    warmup: int,
    runs: int,
    cancel_ms: list[int],
    concurrent_budgets: list[int],
    concurrent_cycles: int,
    cpuset: str | None,
    timeout_s: int,
    allow_env_thread_override: bool,
) -> dict[str, Any]:
    env = dict(os.environ)
    check_thread_env_guard(env, allow_env_thread_override)
    for var in CLEAN_DIAGNOSTIC_ENV_VARS:
        env.pop(var, None)

    argv = [
        probe_bin,
        "--model",
        model,
        "--pack",
        pack,
        "--mode",
        mode,
        "--threads",
        str(threads),
        "--backend",
        backend,
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
    ]
    for wav in wavs:
        argv.extend(["--wav", wav])
    if language:
        argv.extend(["--language", language])
    if not controlled:
        argv.append("--plain")
    if cancel_ms:
        argv.extend(["--cancel-ms", ",".join(str(x) for x in cancel_ms)])
    if mode == "concurrent":
        argv.extend(["--concurrent-budgets", ",".join(str(x) for x in concurrent_budgets)])
        argv.extend(["--concurrent-cycles", str(concurrent_cycles)])

    cmd = wrap_topology_cmd(argv, cpuset)
    with tempfile.TemporaryDirectory(prefix="openasr-perfgate-") as home_dir:
        env["OPENASR_HOME"] = home_dir
        started = time.monotonic()
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        wall_ms = (time.monotonic() - started) * 1000.0
    if proc.returncode != 0:
        # Preserve structured cancel/concurrent failures so perf-gate records FAIL in JSON (exit 1)
        # instead of crashing with exit 2 and no report.
        if mode in ("cancel", "concurrent") and proc.stdout.strip():
            try:
                service, events = parse_jsonl_events(proc.stdout)
                if any(
                    e.get("phase") in ("cancel", "concurrent_cancel") and not e.get("canceled")
                    for e in events
                ):
                    hwm_kib_vals = [
                        e["hwm_kib"] for e in events if isinstance(e.get("hwm_kib"), (int, float))
                    ]
                    peak_mib = max(hwm_kib_vals) / 1024.0 if hwm_kib_vals else None
                    return {
                        "cmd": cmd,
                        "wall_ms": round(wall_ms, 3),
                        "service": service,
                        "runs": events,
                        "peak_mib": round(peak_mib, 3) if peak_mib is not None else None,
                        "returncode": proc.returncode,
                    }
            except RuntimeError:
                pass
        raise RuntimeError(
            f"probe exited {proc.returncode}: {' '.join(cmd)}\nstderr:\n{proc.stderr[-1200:]}"
        )
    service, events = parse_jsonl_events(proc.stdout)
    hwm_kib_vals = [e["hwm_kib"] for e in events if isinstance(e.get("hwm_kib"), (int, float))]
    peak_mib = max(hwm_kib_vals) / 1024.0 if hwm_kib_vals else None
    return {
        "cmd": cmd,
        "wall_ms": round(wall_ms, 3),
        "service": service,
        "runs": events,
        "peak_mib": round(peak_mib, 3) if peak_mib is not None else None,
        "returncode": 0,
    }


def split_peer_cmd(peer_cmd_template: str, *, posix: bool | None = None) -> list[str]:
    use_posix = (os.name != "nt") if posix is None else posix
    tokens = shlex.split(peer_cmd_template, posix=use_posix)
    if not use_posix:
        cleaned: list[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                cleaned.append(tok[1:-1])
            else:
                cleaned.append(tok)
        return cleaned
    return tokens


def run_peer_process(
    peer_cmd_template: str,
    *,
    wav: str,
    threads: int,
    language: str | None,
    model: str,
    cpuset: str | None,
    timeout_s: int,
) -> dict[str, Any]:
    effective_threads = resolve_peer_threads(threads, cpuset)
    tokens = split_peer_cmd(peer_cmd_template)
    argv = [
        tok.format(
            wav=wav,
            threads=effective_threads,
            language=language or "",
            model=model,
        )
        for tok in tokens
    ]
    cmd = wrap_topology_cmd(argv, cpuset)
    started = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    wall_ms = (time.monotonic() - started) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"peer exited {proc.returncode}: {' '.join(cmd)}\nstderr:\n{proc.stderr[-1200:]}"
        )
    # If the peer adapter prints a single JSON object with engine_ms/text, prefer it;
    # otherwise fall back to wall_ms and raw stdout as text.
    engine_ms = wall_ms
    text = proc.stdout.strip()
    peak_mib = None
    last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    if last_line.startswith("{") and last_line.endswith("}"):
        try:
            payload = json.loads(last_line)
            if isinstance(payload, dict) and isinstance(payload.get("engine_ms"), (int, float)):
                engine_ms = float(payload["engine_ms"])
                if isinstance(payload.get("text"), str):
                    text = payload["text"]
                if isinstance(payload.get("peak_mib"), (int, float)):
                    peak_mib = float(payload["peak_mib"])
        except json.JSONDecodeError:
            pass
    return {
        "cmd": cmd,
        "engine_ms": round(engine_ms, 3),
        "wall_ms": round(wall_ms, 3),
        "peak_mib": peak_mib,
        "text": text,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def interleave_order(group_index: int, arms: list[str]) -> list[str]:
    """AB / BA / AB interleaving across process groups."""
    return list(reversed(arms)) if (group_index % 2 == 1) else list(arms)


def summarize_serial_cell(group_records: list[dict[str, Any]]) -> dict[str, Any]:
    group_warm_medians: list[float] = []
    cold_vals: list[float] = []
    switch_medians: list[float] = []
    peak_vals: list[float] = []
    texts: set[str] = set()
    norm_texts: set[str] = set()
    trunc_max = 0

    for rec in group_records:
        runs = rec["runs"]
        warmups = [r for r in runs if r.get("phase") == "warmup"]
        warms = [r for r in runs if r.get("phase") == "warm"]
        if warmups:
            cold_vals.append(float(warmups[0]["engine_ms"]))
        elif warms:
            cold_vals.append(float(warms[0]["engine_ms"]))
        if not warms:
            raise RuntimeError("serial probe record missing 'warm' runs")
        group_warm_medians.append(statistics.median(float(r["engine_ms"]) for r in warms))
        sw_vals = [
            float(r["non_caller_voluntary_switches"])
            for r in warms
            if isinstance(r.get("non_caller_voluntary_switches"), (int, float))
        ]
        if sw_vals:
            switch_medians.append(statistics.median(sw_vals))
        if rec.get("peak_mib") is not None:
            peak_vals.append(float(rec["peak_mib"]))
        for r in warms:
            txt = str(r.get("text", ""))
            texts.add(txt)
            norm_texts.add(normalize_text(txt))
            trunc_max = max(trunc_max, int(r.get("truncated", 0)))

    sorted_texts = sorted(texts)
    sorted_norm_texts = sorted(norm_texts)
    return {
        "groups": len(group_records),
        "warm_group_medians_ms": [round(x, 3) for x in group_warm_medians],
        "warm_median_ms": round(statistics.median(group_warm_medians), 3),
        "cold_median_ms": round(statistics.median(cold_vals), 3) if cold_vals else None,
        "peak_mib": round(max(peak_vals), 3) if peak_vals else None,
        "non_caller_switches_median": (
            round(statistics.median(switch_medians), 1) if switch_medians else None
        ),
        "truncated_max": trunc_max,
        "unique_raw_texts": len(sorted_texts),
        "unique_norm_texts": len(sorted_norm_texts),
        "sample_text": sorted_texts[0] if sorted_texts else "",
        "norm_text": sorted_norm_texts[0] if sorted_norm_texts else "",
        "norm_texts": sorted_norm_texts,
    }


def summarize_cancel_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    latencies: list[float] = []
    recovery_ms: list[float] = []
    peak_vals: list[float] = []
    norm_texts: set[str] = set()
    trunc_max = 0
    failures = 0

    for rec in records:
        if rec.get("peak_mib") is not None:
            peak_vals.append(float(rec["peak_mib"]))
        for r in rec["runs"]:
            phase = r.get("phase")
            if phase == "cancel":
                if not r.get("canceled") or r.get("cancel_latency_ms") is None:
                    failures += 1
                else:
                    latencies.append(float(r["cancel_latency_ms"]))
            elif phase == "recovery":
                recovery_ms.append(float(r["engine_ms"]))
                norm_texts.add(normalize_text(str(r.get("text", ""))))
                trunc_max = max(trunc_max, int(r.get("truncated", 0)))

    return {
        "cancel_count": len(latencies),
        "cancel_failures": failures,
        "cancel_median_ms": round(statistics.median(latencies), 3) if latencies else None,
        "cancel_max_ms": round(max(latencies), 3) if latencies else None,
        "recovery_count": len(recovery_ms),
        "recovery_median_ms": round(statistics.median(recovery_ms), 3) if recovery_ms else None,
        "peak_mib": round(max(peak_vals), 3) if peak_vals else None,
        "truncated_max": trunc_max,
        "norm_texts": sorted(norm_texts),
    }


def summarize_concurrent_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    cancel_latencies: list[float] = []
    normal_latencies: list[float] = []
    normal_by_lane: dict[str, list[float]] = {}
    sibling_latencies: list[float] = []
    sibling_by_lane: dict[str, list[float]] = {}
    recovery_ms: list[float] = []
    peak_vals: list[float] = []
    isolation_mismatches: list[str] = []
    missing_serial_refs: list[str] = []
    cancel_failures = 0
    trunc_max = 0

    for idx, rec in enumerate(records):
        if rec.get("peak_mib") is not None:
            peak_vals.append(float(rec["peak_mib"]))
        ref_by_lane: dict[int, str] = {}
        for r in rec["runs"]:
            if r.get("phase") == "serial_ref":
                ref_by_lane[int(r["lane"])] = normalize_text(str(r.get("text", "")))
                trunc_max = max(trunc_max, int(r.get("truncated", 0)))
        for r in rec["runs"]:
            phase = r.get("phase")
            lane = int(r["lane"])
            lane_key = str(lane)
            if phase == "concurrent_cancel":
                if not r.get("canceled") or r.get("cancel_latency_ms") is None:
                    cancel_failures += 1
                else:
                    cancel_latencies.append(float(r["cancel_latency_ms"]))
            elif phase in ("concurrent_normal", "concurrent_sibling", "recovery"):
                trunc_max = max(trunc_max, int(r.get("truncated", 0)))
                got_norm = normalize_text(str(r.get("text", "")))
                expected_norm = ref_by_lane.get(lane)
                if expected_norm is None:
                    missing_serial_refs.append(f"group={idx} cycle={r.get('cycle')} lane={lane}")
                elif got_norm != expected_norm:
                    isolation_mismatches.append(
                        f"group={idx} cycle={r.get('cycle')} lane={lane} phase={phase}"
                    )
                val_ms = float(r["engine_ms"])
                if phase == "concurrent_normal":
                    normal_latencies.append(val_ms)
                    normal_by_lane.setdefault(lane_key, []).append(val_ms)
                elif phase == "concurrent_sibling":
                    sibling_latencies.append(val_ms)
                    sibling_by_lane.setdefault(lane_key, []).append(val_ms)
                else:
                    recovery_ms.append(val_ms)

    return {
        "cancel_count": len(cancel_latencies),
        "cancel_failures": cancel_failures,
        "cancel_median_ms": (
            round(statistics.median(cancel_latencies), 3) if cancel_latencies else None
        ),
        "cancel_max_ms": round(max(cancel_latencies), 3) if cancel_latencies else None,
        "normal_count": len(normal_latencies),
        "normal_median_ms": (
            round(statistics.median(normal_latencies), 3) if normal_latencies else None
        ),
        "normal_by_lane_median_ms": {
            k: round(statistics.median(v), 3) for k, v in sorted(normal_by_lane.items())
        },
        "sibling_median_ms": (
            round(statistics.median(sibling_latencies), 3) if sibling_latencies else None
        ),
        "sibling_by_lane_median_ms": {
            k: round(statistics.median(v), 3) for k, v in sorted(sibling_by_lane.items())
        },
        "recovery_count": len(recovery_ms),
        "recovery_median_ms": round(statistics.median(recovery_ms), 3) if recovery_ms else None,
        "peak_mib": round(max(peak_vals), 3) if peak_vals else None,
        "truncated_max": trunc_max,
        "isolation_mismatches": isolation_mismatches,
        "missing_serial_refs": missing_serial_refs,
    }


def evaluate_gate(report: dict[str, Any], budgets: GateBudgets) -> dict[str, Any]:
    """Evaluate candidate vs baseline against the approved product boundaries."""
    failures: list[str] = []
    warnings: list[str] = []
    comparisons: dict[str, Any] = {}

    if report.get("mode") == "baseline_only":
        # Still check hard invariants on baseline self-consistency (truncation, cancel/isolation failures).
        for cell_key, cell in report.get("serial", {}).items():
            cand = cell.get("candidate", {})
            if cand.get("unique_norm_texts", 1) > 1:
                warnings.append(f"{cell_key}: baseline text varied across repeats")
        for key, blk in report.get("cancel", {}).items():
            c = blk.get("candidate", {})
            if c.get("cancel_failures", 0) > 0:
                failures.append(f"cancel/{key}: {c['cancel_failures']} cancel failure(s)")
            if c.get("cancel_count", 0) == 0:
                failures.append(f"cancel/{key}: no successful cancel events recorded")
            if c.get("recovery_count", 0) == 0:
                failures.append(f"cancel/{key}: no recovery events recorded")
        for key, blk in report.get("concurrent", {}).items():
            c = blk.get("candidate", {})
            if c.get("cancel_failures", 0) > 0:
                failures.append(f"concurrent/{key}: {c['cancel_failures']} cancel failure(s)")
            if c.get("missing_serial_refs"):
                failures.append(
                    f"concurrent/{key}: missing serial_ref ({c['missing_serial_refs'][0]})"
                )
            if c.get("isolation_mismatches"):
                failures.append(
                    f"concurrent/{key}: isolation mismatch ({len(c['isolation_mismatches'])})"
                )
            if c.get("normal_count", 0) == 0:
                failures.append(f"concurrent/{key}: no concurrent_normal cycle observed")
            if c.get("recovery_count", 0) == 0:
                failures.append(f"concurrent/{key}: no post-concurrency recovery recorded")
        return {
            "passed": not failures,
            "verdict": "BASELINE_OK" if not failures else "FAIL",
            "failures": failures,
            "warnings": warnings,
            "comparisons": comparisons,
        }

    # 1. Serial performance, text parity, truncation, and memory comparison.
    primary_speedups: list[float] = []
    all_speedups: list[float] = []
    serial_comparisons: dict[str, Any] = {}
    for cell_key, cell in report.get("serial", {}).items():
        base = cell["baseline"]
        cand = cell["candidate"]
        speedup_pct = (
            100.0 * (1.0 - cand["warm_median_ms"] / base["warm_median_ms"])
            if base["warm_median_ms"] > 0
            else 0.0
        )
        all_speedups.append(speedup_pct)
        # Exclude unpinned explicit-8 control from primary speedup when other cells exist.
        is_unpinned_explicit = cell.get("topology") == "unpinned" and int(cell.get("budget", 0)) > 0
        if not is_unpinned_explicit:
            primary_speedups.append(speedup_pct)

        if cand["truncated_max"] > base["truncated_max"]:
            failures.append(
                f"serial/{cell_key}: truncation increased ({base['truncated_max']} -> {cand['truncated_max']})"
            )
        if cand.get("unique_norm_texts", 1) > 1:
            failures.append(
                f"serial/{cell_key}: candidate transcript varied across repeats ({cand['unique_norm_texts']} variants)"
            )
        base_norms = base.get("norm_texts") or [base.get("norm_text", "")]
        cand_norms = cand.get("norm_texts") or [cand.get("norm_text", "")]
        if cand_norms != base_norms and not budgets.allow_q8_bounded:
            failures.append(f"serial/{cell_key}: normalized transcript diverged from baseline")

        mem_delta = None
        if base.get("peak_mib") is not None and cand.get("peak_mib") is not None:
            mem_delta = round(cand["peak_mib"] - base["peak_mib"], 3)

        entry: dict[str, Any] = {
            "speedup_pct": round(speedup_pct, 2),
            "base_ms": base["warm_median_ms"],
            "cand_ms": cand["warm_median_ms"],
            "mem_delta_mib": mem_delta,
        }
        if "peer" in cell and isinstance(cell["peer"].get("median_ms"), (int, float)) and cell["peer"]["median_ms"] > 0:
            peer_ms = float(cell["peer"]["median_ms"])
            entry["peer_ms"] = peer_ms
            entry["base_vs_peer_pct"] = round(100.0 * (base["warm_median_ms"] / peer_ms - 1.0), 2)
            entry["cand_vs_peer_pct"] = round(100.0 * (cand["warm_median_ms"] / peer_ms - 1.0), 2)
        serial_comparisons[cell_key] = entry
    comparisons["serial"] = serial_comparisons

    speedup_pool = primary_speedups or all_speedups
    best_primary_speedup = max(speedup_pool) if speedup_pool else 0.0

    # Check memory budget across serial, cancel, and concurrent blocks.
    def check_memory(scope: str, base_mib: float | None, cand_mib: float | None) -> None:
        if base_mib is None or cand_mib is None:
            return
        delta = cand_mib - base_mib
        if best_primary_speedup >= budgets.mem_tradeoff_min_speedup_pct:
            allowed = max(
                budgets.mem_tradeoff_abs_mib,
                base_mib * (budgets.mem_tradeoff_rel_pct / 100.0),
            )
        else:
            allowed = budgets.mem_strict_abs_mib
        if delta > allowed:
            failures.append(
                f"memory/{scope}: peak RSS +{delta:.2f} MiB exceeds budget +{allowed:.2f} MiB "
                f"(base={base_mib:.1f}, cand={cand_mib:.1f}, best_speedup={best_primary_speedup:.2f}%)"
            )

    for cell_key, cell in report.get("serial", {}).items():
        check_memory(f"serial:{cell_key}", cell["baseline"].get("peak_mib"), cell["candidate"].get("peak_mib"))

    # 2. Serial timed cancellation & recovery budget.
    cancel_comparisons: dict[str, Any] = {}
    for key, blk in report.get("cancel", {}).items():
        base = blk["baseline"]
        cand = blk["candidate"]
        if cand["cancel_failures"] > 0:
            failures.append(f"cancel/{key}: {cand['cancel_failures']} cancel failure(s)")
            continue
        if cand.get("cancel_count", 0) == 0 or base.get("cancel_count", 0) == 0:
            failures.append(f"cancel/{key}: missing cancel measurements")
            continue
        if cand.get("recovery_count", 0) == 0 or base.get("recovery_count", 0) == 0:
            failures.append(f"cancel/{key}: missing recovery measurements")
            continue
        if cand["truncated_max"] > base["truncated_max"]:
            failures.append(f"cancel/{key}: recovery truncation increased")
        if cand["norm_texts"] != base["norm_texts"] and not budgets.allow_q8_bounded:
            failures.append(f"cancel/{key}: recovery transcript diverged from baseline")
        if base["cancel_median_ms"] is not None and cand["cancel_median_ms"] is not None:
            delta_med = cand["cancel_median_ms"] - base["cancel_median_ms"]
            delta_max = cand["cancel_max_ms"] - base["cancel_max_ms"]
            cancel_comparisons[key] = {
                "base_median_ms": base["cancel_median_ms"],
                "cand_median_ms": cand["cancel_median_ms"],
                "delta_median_ms": round(delta_med, 3),
                "base_max_ms": base["cancel_max_ms"],
                "cand_max_ms": cand["cancel_max_ms"],
                "delta_max_ms": round(delta_max, 3),
            }
            within_budget = (
                cand["cancel_median_ms"] <= budgets.serial_cancel_abs_ms
                or delta_med <= budgets.serial_cancel_delta_ms
            )
            if not within_budget:
                failures.append(
                    f"cancel/{key}: median {cand['cancel_median_ms']:.2f}ms "
                    f"(delta +{delta_med:.2f}ms) exceeds budget "
                    f"(abs<={budgets.serial_cancel_abs_ms}ms or delta<={budgets.serial_cancel_delta_ms}ms)"
                )
            if (
                cand["cancel_max_ms"] > budgets.serial_cancel_tail_abs_ms
                and delta_max > budgets.serial_cancel_tail_delta_ms
            ):
                failures.append(
                    f"cancel/{key}: max tail {cand['cancel_max_ms']:.2f}ms "
                    f"(delta +{delta_max:.2f}ms) exceeds tail guard"
                )
        check_memory(f"cancel:{key}", base.get("peak_mib"), cand.get("peak_mib"))
    comparisons["cancel"] = cancel_comparisons

    # 3. 4-way mixed-budget concurrent cancel, isolation, and per-lane normal latency.
    conc_comparisons: dict[str, Any] = {}
    for key, blk in report.get("concurrent", {}).items():
        base = blk["baseline"]
        cand = blk["candidate"]
        if cand["cancel_failures"] > 0:
            failures.append(f"concurrent/{key}: {cand['cancel_failures']} cancel failure(s)")
        if cand.get("missing_serial_refs"):
            failures.append(
                f"concurrent/{key}: missing serial_ref ({cand['missing_serial_refs'][0]})"
            )
        if cand["isolation_mismatches"]:
            failures.append(
                f"concurrent/{key}: isolation mismatch ({cand['isolation_mismatches'][0]})"
            )
        if cand.get("recovery_count", 0) == 0:
            failures.append(f"concurrent/{key}: missing post-concurrency recovery run")
        if cand["truncated_max"] > base["truncated_max"]:
            failures.append(f"concurrent/{key}: truncation increased under concurrency")

        entry: dict[str, Any] = {}
        if (base.get("cancel_count", 0) > 0) != (cand.get("cancel_count", 0) > 0):
            failures.append(f"concurrent/{key}: mismatched concurrent cancel event coverage")
        if base["cancel_median_ms"] is not None and cand["cancel_median_ms"] is not None:
            delta_med = cand["cancel_median_ms"] - base["cancel_median_ms"]
            entry.update(
                {
                    "base_cancel_median_ms": base["cancel_median_ms"],
                    "cand_cancel_median_ms": cand["cancel_median_ms"],
                    "delta_cancel_median_ms": round(delta_med, 3),
                }
            )
            if (
                cand["cancel_median_ms"] > budgets.conc_cancel_abs_ms
                or delta_med > budgets.conc_cancel_delta_ms
            ):
                failures.append(
                    f"concurrent/{key}: cancel median {cand['cancel_median_ms']:.2f}ms "
                    f"(delta +{delta_med:.2f}ms) exceeds budget "
                    f"(abs<={budgets.conc_cancel_abs_ms}ms and delta<={budgets.conc_cancel_delta_ms}ms)"
                )
        # Check per-lane concurrent normal-request and sibling latency (prevents hiding single-lane starvation).
        if cand.get("normal_count", 0) == 0 or base.get("normal_count", 0) == 0:
            failures.append(
                f"concurrent/{key}: missing concurrent_normal cycle (set --concurrent-cycles >= 2)"
            )
        lane_normal_deltas: dict[str, float] = {}
        base_lanes = base.get("normal_by_lane_median_ms") or {}
        cand_lanes = cand.get("normal_by_lane_median_ms") or {}
        for lane_key, b_ms in base_lanes.items():
            c_ms = cand_lanes.get(lane_key)
            if c_ms is not None and b_ms > 0:
                reg_pct = 100.0 * (c_ms / b_ms - 1.0)
                lane_normal_deltas[lane_key] = round(reg_pct, 2)
                if reg_pct > budgets.conc_normal_max_reg_pct:
                    failures.append(
                        f"concurrent/{key}: lane {lane_key} concurrent normal-request latency "
                        f"regressed +{reg_pct:.2f}% (budget <=+{budgets.conc_normal_max_reg_pct:.1f}%)"
                    )
        if lane_normal_deltas:
            entry["normal_by_lane_delta_pct"] = lane_normal_deltas
        if (
            base["normal_median_ms"] is not None
            and cand["normal_median_ms"] is not None
            and base["normal_median_ms"] > 0
        ):
            reg_pct = 100.0 * (cand["normal_median_ms"] / base["normal_median_ms"] - 1.0)
            entry.update(
                {
                    "base_normal_median_ms": base["normal_median_ms"],
                    "cand_normal_median_ms": cand["normal_median_ms"],
                    "normal_latency_delta_pct": round(reg_pct, 2),
                }
            )
            if reg_pct > budgets.conc_normal_max_reg_pct and not lane_normal_deltas:
                failures.append(
                    f"concurrent/{key}: concurrent normal-request latency regressed "
                    f"+{reg_pct:.2f}% (budget <=+{budgets.conc_normal_max_reg_pct:.1f}%)"
                )
        lane_sib_deltas: dict[str, float] = {}
        for lane_key, b_ms in (base.get("sibling_by_lane_median_ms") or {}).items():
            c_ms = (cand.get("sibling_by_lane_median_ms") or {}).get(lane_key)
            if c_ms is not None and b_ms > 0:
                reg_pct = 100.0 * (c_ms / b_ms - 1.0)
                lane_sib_deltas[lane_key] = round(reg_pct, 2)
                if reg_pct > budgets.conc_normal_max_reg_pct:
                    failures.append(
                        f"concurrent/{key}: lane {lane_key} cancel-wave sibling latency "
                        f"regressed +{reg_pct:.2f}% (budget <=+{budgets.conc_normal_max_reg_pct:.1f}%)"
                    )
        if lane_sib_deltas:
            entry["sibling_by_lane_delta_pct"] = lane_sib_deltas
        conc_comparisons[key] = entry
        check_memory(f"concurrent:{key}", base.get("peak_mib"), cand.get("peak_mib"))
    comparisons["concurrent"] = conc_comparisons

    # 4. Optional QA manifest WER/CER checks.
    qa_comparisons: dict[str, Any] = {}
    for clip_id, blk in report.get("qa", {}).items():
        base = blk["baseline"]
        cand = blk["candidate"]
        if cand["truncated"] > base["truncated"]:
            failures.append(f"qa/{clip_id}: truncation increased")
        lang = blk.get("lang", "en")
        is_char = lang.lower().startswith(("zh", "cmn", "ja", "yue"))
        rate_delta = None
        if base.get("error_rate") is not None and cand.get("error_rate") is not None:
            rate_delta = round(cand["error_rate"] - base["error_rate"], 6)
            limit = budgets.q8_max_cer_delta_abs if is_char else budgets.q8_max_wer_delta_abs
            if rate_delta > limit:
                failures.append(
                    f"qa/{clip_id}: {'CER' if is_char else 'WER'} regressed "
                    f"+{rate_delta:.4f} (base={base['error_rate']:.4f}, cand={cand['error_rate']:.4f})"
                )
        elif cand["norm_text"] != base["norm_text"] and not budgets.allow_q8_bounded:
            failures.append(f"qa/{clip_id}: normalized transcript diverged")
        qa_comparisons[clip_id] = {
            "base_error_rate": base.get("error_rate"),
            "cand_error_rate": cand.get("error_rate"),
            "delta_error_rate": rate_delta,
            "raw_identical": base.get("text") == cand.get("text"),
            "norm_identical": base.get("norm_text") == cand.get("norm_text"),
        }
    if qa_comparisons:
        comparisons["qa"] = qa_comparisons

    return {
        "passed": not failures,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": warnings,
        "comparisons": comparisons,
    }


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def execute_gate(args: argparse.Namespace) -> dict[str, Any]:
    is_ship = args.gate_mode == "ship"
    groups = args.groups if args.groups is not None else (3 if is_ship else 1)
    topologies = [parse_topology(t) for t in _parse_str_csv(args.topologies)]
    budgets = _parse_int_csv(args.budgets)
    control_modes = _parse_str_csv(args.control_modes)
    for cm in control_modes:
        if cm not in ("controlled", "plain"):
            raise ValueError(f"invalid control mode '{cm}' (expected controlled|plain)")
    cancel_ms = _parse_int_csv(args.cancel_ms) if args.cancel_ms else []
    conc_budgets = _parse_int_csv(args.concurrent_budgets)
    conc_wavs = [p.resolve() for p in (args.concurrent_wav or [args.wav])]
    if not args.skip_concurrent and cancel_ms and args.concurrent_cycles < 2:
        raise ValueError("--concurrent-cycles must be >= 2 when concurrent cancellation is enabled")

    arms = ["baseline", "candidate"] if args.baseline_probe else ["candidate"]
    probe_by_arm = {"candidate": str(args.probe.resolve())}
    if args.baseline_probe:
        probe_by_arm["baseline"] = str(args.baseline_probe.resolve())

    report: dict[str, Any] = {
        "schema": "openasr.modelbench.perf_gate.v1",
        "gate_mode": args.gate_mode,
        "mode": "compare" if args.baseline_probe else "baseline_only",
        "model": args.model,
        "pack": str(args.pack.resolve()),
        "wav": str(args.wav.resolve()),
        "backend": args.backend,
        "groups": groups,
        "serial": {},
        "cancel": {},
        "concurrent": {},
        "qa": {},
    }

    # 1. Serial latency cells (interleaved AB/BA/AB across process groups).
    for topo_name, cpuset in topologies:
        for budget in budgets:
            for ctrl_mode in control_modes:
                controlled = ctrl_mode == "controlled"
                cell_key = f"{topo_name}|t={budget}|{ctrl_mode}"
                arm_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
                peer_records: list[dict[str, Any]] = []
                group_arms = list(arms) + (["peer"] if args.peer_cmd else [])

                for g in range(groups):
                    for arm in interleave_order(g, group_arms):
                        if arm == "peer":
                            peer_records.append(
                                run_peer_process(
                                    args.peer_cmd,
                                    wav=str(args.wav.resolve()),
                                    threads=budget,
                                    language=args.language,
                                    model=args.model,
                                    cpuset=cpuset,
                                    timeout_s=args.timeout,
                                )
                            )
                        else:
                            arm_records[arm].append(
                                run_probe_process(
                                    probe_by_arm[arm],
                                    model=args.model,
                                    pack=str(args.pack.resolve()),
                                    wavs=[str(args.wav.resolve())],
                                    mode="serial",
                                    threads=budget,
                                    backend=args.backend,
                                    controlled=controlled,
                                    language=args.language,
                                    warmup=args.warmup,
                                    runs=args.runs,
                                    cancel_ms=[],
                                    concurrent_budgets=conc_budgets,
                                    concurrent_cycles=args.concurrent_cycles,
                                    cpuset=cpuset,
                                    timeout_s=args.timeout,
                                    allow_env_thread_override=args.allow_env_thread_override,
                                )
                            )
                cell_obj: dict[str, Any] = {
                    "topology": topo_name,
                    "budget": budget,
                    "controlled": controlled,
                }
                for arm in arms:
                    cell_obj[arm] = summarize_serial_cell(arm_records[arm])
                if peer_records:
                    peer_vals = [float(p["engine_ms"]) for p in peer_records]
                    cell_obj["peer"] = {
                        "runs": len(peer_records),
                        "group_ms": [round(x, 3) for x in peer_vals],
                        "median_ms": round(statistics.median(peer_vals), 3),
                        "sample_text": peer_records[0]["text"],
                        "norm_text": normalize_text(peer_records[0]["text"]),
                    }
                report["serial"][cell_key] = cell_obj

    # 2. Serial timed cancellation + recovery.
    if cancel_ms and not args.skip_cancel:
        cancel_topos = topologies if is_ship else topologies[:1]
        cancel_budgets = budgets if is_ship else budgets[:1]
        for topo_name, cpuset in cancel_topos:
            for budget in cancel_budgets:
                key = f"{topo_name}|t={budget}"
                arm_records = {a: [] for a in arms}
                cancel_groups = 2 if is_ship else 1
                for g in range(cancel_groups):
                    for arm in interleave_order(g, arms):
                        arm_records[arm].append(
                            run_probe_process(
                                probe_by_arm[arm],
                                model=args.model,
                                pack=str(args.pack.resolve()),
                                wavs=[str(args.wav.resolve())],
                                mode="cancel",
                                threads=budget,
                                backend=args.backend,
                                controlled=True,
                                language=args.language,
                                warmup=args.warmup,
                                runs=1,
                                cancel_ms=cancel_ms,
                                concurrent_budgets=conc_budgets,
                                concurrent_cycles=args.concurrent_cycles,
                                cpuset=cpuset,
                                timeout_s=args.timeout,
                                allow_env_thread_override=args.allow_env_thread_override,
                            )
                        )
                report["cancel"][key] = {
                    arm: summarize_cancel_records(arm_records[arm]) for arm in arms
                }

    # 3. 4-way mixed-budget concurrent cancel, isolation, and normal latency.
    if not args.skip_concurrent:
        conc_topos = topologies if is_ship else topologies[:1]
        conc_groups = 2 if is_ship else 1
        for topo_name, cpuset in conc_topos:
            arm_records = {a: [] for a in arms}
            for g in range(conc_groups):
                for arm in interleave_order(g, arms):
                    arm_records[arm].append(
                        run_probe_process(
                            probe_by_arm[arm],
                            model=args.model,
                            pack=str(args.pack.resolve()),
                            wavs=[str(w) for w in conc_wavs],
                            mode="concurrent",
                            threads=conc_budgets[0],
                            backend=args.backend,
                            controlled=True,
                            language=args.language,
                            warmup=0,
                            runs=1,
                            cancel_ms=cancel_ms[:1],
                            concurrent_budgets=conc_budgets,
                            concurrent_cycles=args.concurrent_cycles,
                            cpuset=cpuset,
                            timeout_s=args.timeout,
                            allow_env_thread_override=args.allow_env_thread_override,
                        )
                    )
            report["concurrent"][topo_name] = {
                arm: summarize_concurrent_records(arm_records[arm]) for arm in arms
            }

    # 4. Optional QA manifest (multi-clip WER/CER & longform check).
    if args.qa_manifest:
        qa_entries = json.loads(Path(args.qa_manifest).read_text(encoding="utf-8"))
        topo_name, cpuset = topologies[0]
        qa_budget = budgets[0]
        for item in qa_entries:
            clip_id = item["id"]
            clip_wav = str(item["wav"])
            clip_lang = item.get("lang", args.language or "en")
            ref_text = item.get("ref")
            if ref_text is None and item.get("ref_file"):
                ref_text = Path(item["ref_file"]).read_text(encoding="utf-8")
            ref_units = text_units(ref_text, clip_lang) if ref_text is not None else None
            qa_blk: dict[str, Any] = {"wav": clip_wav, "lang": clip_lang}
            for arm in arms:
                rec = run_probe_process(
                    probe_by_arm[arm],
                    model=args.model,
                    pack=str(args.pack.resolve()),
                    wavs=[str(Path(clip_wav).resolve())],
                    mode="serial",
                    threads=qa_budget,
                    backend=args.backend,
                    controlled=True,
                    language=item.get("language", args.language),
                    warmup=0,
                    runs=1,
                    cancel_ms=[],
                    concurrent_budgets=conc_budgets,
                    concurrent_cycles=1,
                    cpuset=cpuset,
                    timeout_s=args.timeout,
                    allow_env_thread_override=args.allow_env_thread_override,
                )
                row = rec["runs"][0]
                txt = str(row.get("text", ""))
                err_rate = None
                edits = None
                if ref_units:
                    hyp_units = text_units(txt, clip_lang)
                    edits = edit_distance(ref_units, hyp_units)
                    err_rate = round(edits / len(ref_units), 6)
                qa_blk[arm] = {
                    "engine_ms": row["engine_ms"],
                    "truncated": int(row.get("truncated", 0)),
                    "text": txt,
                    "norm_text": normalize_text(txt),
                    "edits": edits,
                    "ref_len": len(ref_units) if ref_units else None,
                    "error_rate": err_rate,
                    "peak_mib": rec.get("peak_mib"),
                }
            report["qa"][clip_id] = qa_blk

    gate_budgets = GateBudgets(
        serial_cancel_abs_ms=args.serial_cancel_abs_ms,
        serial_cancel_delta_ms=args.serial_cancel_delta_ms,
        conc_cancel_abs_ms=args.conc_cancel_abs_ms,
        conc_cancel_delta_ms=args.conc_cancel_delta_ms,
        conc_normal_max_reg_pct=args.conc_normal_max_reg_pct,
        mem_tradeoff_min_speedup_pct=args.mem_tradeoff_min_speedup_pct,
        mem_tradeoff_abs_mib=args.mem_tradeoff_abs_mib,
        mem_tradeoff_rel_pct=args.mem_tradeoff_rel_pct,
        mem_strict_abs_mib=args.mem_strict_abs_mib,
        allow_q8_bounded=args.allow_q8_bounded,
        q8_max_wer_delta_abs=args.q8_max_wer_delta_abs,
        q8_max_cer_delta_abs=args.q8_max_cer_delta_abs,
    )
    report["gate"] = evaluate_gate(report, gate_budgets)
    return report


def format_summary(report: dict[str, Any]) -> str:
    gate = report["gate"]
    lines = [
        f"perf-gate ({report['gate_mode']} / {report['mode']}) model={report['model']} verdict={gate['verdict']}"
    ]
    for key, cell in report["serial"].items():
        cand = cell["candidate"]
        parts = [f"cand={cand['warm_median_ms']:.1f}ms"]
        if "baseline" in cell:
            base = cell["baseline"]
            comp = gate["comparisons"]["serial"][key]
            parts.insert(0, f"base={base['warm_median_ms']:.1f}ms")
            parts.append(f"speedup={comp['speedup_pct']:+.2f}%")
        if "peer" in cell and isinstance(cell["peer"].get("median_ms"), (int, float)) and cell["peer"]["median_ms"] > 0:
            peer_ms = float(cell["peer"]["median_ms"])
            gap = 100.0 * (cand["warm_median_ms"] / peer_ms - 1.0)
            parts.append(f"peer={peer_ms:.1f}ms (gap={gap:+.2f}%)")
        if cand.get("non_caller_switches_median") is not None:
            parts.append(f"nvcsw={cand['non_caller_switches_median']:.0f}")
        if cand.get("peak_mib") is not None:
            parts.append(f"peak={cand['peak_mib']:.1f}MiB")
        lines.append(f"  [serial] {key}: " + ", ".join(parts))

    for key, blk in report["cancel"].items():
        cand = blk["candidate"]
        extra = ""
        if "baseline" in blk and key in gate["comparisons"].get("cancel", {}):
            c = gate["comparisons"]["cancel"][key]
            extra = f" (base={c['base_median_ms']:.2f}ms, delta={c['delta_median_ms']:+.2f}ms)"
        lines.append(
            f"  [cancel] {key}: med={cand['cancel_median_ms']}ms max={cand['cancel_max_ms']}ms{extra}"
        )

    for key, blk in report["concurrent"].items():
        cand = blk["candidate"]
        extra = ""
        if "baseline" in blk and key in gate["comparisons"].get("concurrent", {}):
            c = gate["comparisons"]["concurrent"][key]
            if "delta_cancel_median_ms" in c:
                extra += f" cancel_delta={c['delta_cancel_median_ms']:+.2f}ms"
            if "normal_latency_delta_pct" in c:
                extra += f" normal_delta={c['normal_latency_delta_pct']:+.2f}%"
        lines.append(
            f"  [concurrent] {key}: cancel_med={cand['cancel_median_ms']}ms "
            f"normal_med={cand['normal_median_ms']}ms mismatches={len(cand['isolation_mismatches'])}{extra}"
        )

    if gate["failures"]:
        lines.append("  FAILURES:")
        for item in gate["failures"]:
            lines.append(f"    - {item}")
    if gate["warnings"]:
        lines.append("  WARNINGS:")
        for item in gate["warnings"]:
            lines.append(f"    - {item}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="gate_mode", required=True)
    for mode_name, default_topos, default_budgets, default_cycles in (
        ("fast", "unpinned", "0", 2),
        ("ship", "pinned:0-7,unpinned", "0,8", 2),
    ):
        p = sub.add_parser(mode_name, help=f"run standardized {mode_name} performance gate")
        p.add_argument("--probe", required=True, type=Path, help="candidate perf_gate_probe binary")
        p.add_argument("--baseline-probe", type=Path, help="baseline perf_gate_probe binary for A/B")
        p.add_argument("--model", required=True, help="OpenASR model id")
        p.add_argument("--pack", required=True, type=Path, help="verified .oasr model pack path")
        p.add_argument("--wav", required=True, type=Path, help="primary representative WAV path")
        p.add_argument(
            "--concurrent-wav",
            action="append",
            type=Path,
            help="distinct WAV paths for mixed-budget concurrency isolation (repeatable)",
        )
        p.add_argument("--language", help="optional language hint")
        p.add_argument("--backend", default="cpu", help="execution target (cpu|auto|accelerated|<device-id>)")
        p.add_argument("--topologies", default=default_topos, help="CSV of 'unpinned' or 'pinned:<cpuset>'")
        p.add_argument("--budgets", default=default_budgets, help="CSV of request-level thread budgets (0=default)")
        p.add_argument("--control-modes", default="controlled", help="CSV of controlled,plain")
        p.add_argument("--groups", type=int, help="process groups (default 1 for fast, 3 for ship)")
        p.add_argument("--warmup", type=int, default=1)
        p.add_argument("--runs", type=int, default=3)
        p.add_argument("--cancel-ms", default="130,600", help="CSV of cancellation delays in ms")
        p.add_argument("--concurrent-budgets", default="8,2,0,4", help="CSV of concurrent lane thread budgets")
        p.add_argument("--concurrent-cycles", type=int, default=default_cycles)
        p.add_argument("--skip-cancel", action="store_true")
        p.add_argument("--skip-concurrent", action="store_true")
        p.add_argument("--peer-cmd", help="optional peer CLI command template using {wav} {threads} {language} {model}")
        p.add_argument("--qa-manifest", type=Path, help="optional JSON list of {id,wav,ref|ref_file,lang}")
        p.add_argument("--timeout", type=int, default=600)
        p.add_argument("--allow-env-thread-override", action="store_true")
        p.add_argument("--out", type=Path, help="write full JSON report to path")
        p.add_argument("--json", action="store_true", help="print full JSON report to stdout")
        # Product engineering boundary overrides (defaults match approved blueprint).
        p.add_argument("--serial-cancel-abs-ms", type=float, default=30.0)
        p.add_argument("--serial-cancel-delta-ms", type=float, default=5.0)
        p.add_argument("--conc-cancel-abs-ms", type=float, default=50.0)
        p.add_argument("--conc-cancel-delta-ms", type=float, default=10.0)
        p.add_argument("--conc-normal-max-reg-pct", type=float, default=10.0)
        p.add_argument("--mem-tradeoff-min-speedup-pct", type=float, default=10.0)
        p.add_argument("--mem-tradeoff-abs-mib", type=float, default=25.0)
        p.add_argument("--mem-tradeoff-rel-pct", type=float, default=3.0)
        p.add_argument("--mem-strict-abs-mib", type=float, default=10.0)
        p.add_argument("--allow-q8-bounded", action="store_true")
        p.add_argument("--q8-max-wer-delta-abs", type=float, default=0.0)
        p.add_argument("--q8-max-cer-delta-abs", type=float, default=0.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = execute_gate(args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"perf-gate error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_summary(report))
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
