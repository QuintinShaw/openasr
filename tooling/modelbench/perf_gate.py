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
from decimal import Decimal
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

import perf_gate_scope


THREAD_ENV_VAR = "OPENASR_GGML_CPU_THREADS"
DEFAULT_MAX_CONCURRENT_CYCLES = 48
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ERROR = 2
EXIT_INCONCLUSIVE = 3
CLEAN_DIAGNOSTIC_ENV_VARS = (
    "OPENASR_DIAGNOSTICS",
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
    conc_lane_max_reg_pct: float = 100.0
    conc_lane_tail_max_reg_pct: float = 200.0
    conc_lane_tail_min_delta_ms: float = 1000.0
    mem_tradeoff_min_speedup_pct: float = 10.0
    mem_tradeoff_abs_mib: float = 25.0
    mem_tradeoff_rel_pct: float = 3.0
    mem_strict_abs_mib: float = 10.0
    allow_q8_bounded: bool = False
    q8_max_wer_delta_abs: float = 0.0
    q8_max_cer_delta_abs: float = 0.0
    aa_noise_multiplier: float = 1.15
    default_max_concurrent_cycles: int = DEFAULT_MAX_CONCURRENT_CYCLES
    protection_mode: bool = False
    protection_serial_max_reg_pct: float = 3.0


def _rel_reg_pct(base_val: float, cand_val: float) -> float:
    return 100.0 * (cand_val - base_val) / base_val


def _exceeds_rel_pct(base_val: float, cand_val: float, max_pct: float) -> bool:
    base_d = Decimal(str(base_val))
    cand_d = Decimal(str(cand_val))
    max_d = Decimal(str(max_pct))
    return (cand_d - base_d) * Decimal("100") > base_d * max_d


def _exceeds_abs_delta(base_val: float, cand_val: float, max_delta: float) -> bool:
    return Decimal(str(cand_val)) - Decimal(str(base_val)) > Decimal(str(max_delta))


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


def parse_jsonl_stream(stdout: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    service: dict[str, Any] = {}
    runs: list[dict[str, Any]] = []
    hwm_reset: dict[str, Any] | None = None
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"malformed probe JSON line: {line[:120]}") from exc
        event = obj.get("event")
        if event == "service":
            service = obj
        elif event == "run":
            runs.append(obj)
        elif event == "hwm_reset":
            hwm_reset = obj
    if not runs:
        raise RuntimeError("probe emitted no run events")
    return service, runs, hwm_reset


def parse_jsonl_events(stdout: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    service, runs, _ = parse_jsonl_stream(stdout)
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
    reset_hwm_after_warmup: bool = False,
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
    if reset_hwm_after_warmup:
        argv.append("--reset-hwm-after-warmup")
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
        # Preserve structured cancel/concurrent or HWM-reset verification failures so
        # perf-gate records FAIL in JSON (exit 1) instead of crashing with exit 2.
        if proc.stdout.strip() and (mode in ("cancel", "concurrent") or reset_hwm_after_warmup):
            try:
                service, events, hwm_reset = parse_jsonl_stream(proc.stdout)
                cancel_failed = mode in ("cancel", "concurrent") and any(
                    e.get("phase") in ("cancel", "concurrent_cancel") and not e.get("canceled")
                    for e in events
                )
                hwm_reset_failed = (
                    reset_hwm_after_warmup
                    and isinstance(hwm_reset, dict)
                    and not bool(hwm_reset.get("verified"))
                )
                if cancel_failed or hwm_reset_failed:
                    hwm_kib_vals = [
                        e["hwm_kib"] for e in events if isinstance(e.get("hwm_kib"), (int, float))
                    ]
                    peak_mib = max(hwm_kib_vals) / 1024.0 if hwm_kib_vals else None
                    return {
                        "cmd": cmd,
                        "wall_ms": round(wall_ms, 3),
                        "service": service,
                        "runs": events,
                        "hwm_reset": hwm_reset,
                        "peak_mib": round(peak_mib, 3) if peak_mib is not None else None,
                        "warm_peak_mib": None,
                        "returncode": proc.returncode,
                    }
            except RuntimeError:
                pass
        raise RuntimeError(
            f"probe exited {proc.returncode}: {' '.join(cmd)}\nstderr:\n{proc.stderr[-1200:]}"
        )
    service, events, hwm_reset = parse_jsonl_stream(proc.stdout)
    hwm_kib_vals = [e["hwm_kib"] for e in events if isinstance(e.get("hwm_kib"), (int, float))]
    peak_mib = max(hwm_kib_vals) / 1024.0 if hwm_kib_vals else None
    warm_hwm_vals = [
        e["hwm_kib"]
        for e in events
        if e.get("phase") == "warm" and isinstance(e.get("hwm_kib"), (int, float))
    ]
    warm_peak_mib = max(warm_hwm_vals) / 1024.0 if warm_hwm_vals else peak_mib
    return {
        "cmd": cmd,
        "wall_ms": round(wall_ms, 3),
        "service": service,
        "runs": events,
        "hwm_reset": hwm_reset,
        "peak_mib": round(peak_mib, 3) if peak_mib is not None else None,
        "warm_peak_mib": round(warm_peak_mib, 3) if warm_peak_mib is not None else None,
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
    normal_wave_makespans: list[float] = []
    sibling_latencies: list[float] = []
    sibling_by_lane: dict[str, list[float]] = {}
    cancel_wave_makespans: list[float] = []
    recovery_ms: list[float] = []
    peak_vals: list[float] = []
    isolation_mismatches: list[str] = []
    missing_serial_refs: list[str] = []
    wave_integrity_errors: list[str] = []
    cancel_failures = 0
    trunc_max = 0

    for idx, rec in enumerate(records):
        if rec.get("peak_mib") is not None:
            peak_vals.append(float(rec["peak_mib"]))
        ref_by_lane: dict[int, str] = {}
        normal_waves: dict[int, list[float]] = {}
        normal_wave_lanes: dict[int, set[int]] = {}
        cancel_waves: dict[int, list[float]] = {}
        cancel_wave_lanes: dict[int, set[int]] = {}
        cancel_lanes_by_cycle: dict[int, set[int]] = {}
        seen_lanes_by_cycle: dict[int, set[int]] = {}
        for r in rec["runs"]:
            if r.get("phase") == "serial_ref":
                ref_lane = int(r["lane"])
                if ref_lane in ref_by_lane:
                    wave_integrity_errors.append(
                        f"group={idx} lane={ref_lane}: duplicate serial_ref"
                    )
                ref_by_lane[ref_lane] = normalize_text(str(r.get("text", "")))
                trunc_max = max(trunc_max, int(r.get("truncated", 0)))
        expected_lanes = set(ref_by_lane.keys())
        if not expected_lanes:
            wave_integrity_errors.append(f"group={idx}: missing serial_ref lane set")
        for r in rec["runs"]:
            phase = r.get("phase")
            lane = int(r["lane"])
            lane_key = str(lane)
            if phase in ("concurrent_cancel", "concurrent_normal", "concurrent_sibling"):
                raw_cycle = r.get("cycle")
                if not isinstance(raw_cycle, int) or isinstance(raw_cycle, bool) or raw_cycle < 1:
                    wave_integrity_errors.append(
                        f"group={idx} lane={lane} phase={phase}: invalid cycle {raw_cycle!r}"
                    )
                    cycle_int: int | None = None
                else:
                    cycle_int = raw_cycle
                    if expected_lanes and lane not in expected_lanes:
                        wave_integrity_errors.append(
                            f"group={idx} cycle={cycle_int} lane={lane} phase={phase}: "
                            f"unexpected lane outside serial_ref {sorted(expected_lanes)}"
                        )
                    seen = seen_lanes_by_cycle.setdefault(cycle_int, set())
                    if lane in seen:
                        wave_integrity_errors.append(
                            f"group={idx} cycle={cycle_int} lane={lane} phase={phase}: duplicate lane in wave"
                        )
                    seen.add(lane)
            else:
                cycle_int = None

            if phase == "concurrent_cancel":
                if cycle_int is not None:
                    cancel_lanes_by_cycle.setdefault(cycle_int, set()).add(lane)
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
                    if cycle_int is not None:
                        normal_waves.setdefault(cycle_int, []).append(val_ms)
                        normal_wave_lanes.setdefault(cycle_int, set()).add(lane)
                elif phase == "concurrent_sibling":
                    sibling_latencies.append(val_ms)
                    sibling_by_lane.setdefault(lane_key, []).append(val_ms)
                    if cycle_int is not None:
                        cancel_waves.setdefault(cycle_int, []).append(val_ms)
                        cancel_wave_lanes.setdefault(cycle_int, set()).add(lane)
                else:
                    recovery_ms.append(val_ms)

        for cycle_int in sorted(seen_lanes_by_cycle):
            has_normal = cycle_int in normal_wave_lanes
            has_cancel_family = (
                cycle_int in cancel_lanes_by_cycle or cycle_int in cancel_wave_lanes
            )
            if has_normal and has_cancel_family:
                wave_integrity_errors.append(
                    f"group={idx} cycle={cycle_int}: mixed normal and cancel phases in same wave"
                )
            elif has_normal:
                obs_lanes = normal_wave_lanes[cycle_int]
                if expected_lanes and obs_lanes != expected_lanes:
                    wave_integrity_errors.append(
                        f"group={idx} cycle={cycle_int}: incomplete normal wave lanes "
                        f"got={sorted(obs_lanes)} expected={sorted(expected_lanes)}"
                    )
            elif has_cancel_family:
                obs_cancel = cancel_lanes_by_cycle.get(cycle_int, set())
                obs_sib = cancel_wave_lanes.get(cycle_int, set())
                if not obs_cancel or (expected_lanes and (obs_cancel | obs_sib) != expected_lanes):
                    wave_integrity_errors.append(
                        f"group={idx} cycle={cycle_int}: incomplete cancel wave lanes "
                        f"cancel={sorted(obs_cancel)} sibling={sorted(obs_sib)} "
                        f"expected={sorted(expected_lanes)}"
                    )

        for wave_vals in normal_waves.values():
            normal_wave_makespans.append(max(wave_vals))
        for wave_vals in cancel_waves.values():
            cancel_wave_makespans.append(max(wave_vals))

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
        "normal_wave_makespan_median_ms": (
            round(statistics.median(normal_wave_makespans), 3) if normal_wave_makespans else None
        ),
        "normal_by_lane_median_ms": {
            k: round(statistics.median(v), 3) for k, v in sorted(normal_by_lane.items())
        },
        "normal_by_lane_max_ms": {
            k: round(max(v), 3) for k, v in sorted(normal_by_lane.items())
        },
        "sibling_median_ms": (
            round(statistics.median(sibling_latencies), 3) if sibling_latencies else None
        ),
        "cancel_wave_makespan_median_ms": (
            round(statistics.median(cancel_wave_makespans), 3) if cancel_wave_makespans else None
        ),
        "sibling_by_lane_median_ms": {
            k: round(statistics.median(v), 3) for k, v in sorted(sibling_by_lane.items())
        },
        "sibling_by_lane_max_ms": {
            k: round(max(v), 3) for k, v in sorted(sibling_by_lane.items())
        },
        "recovery_count": len(recovery_ms),
        "recovery_median_ms": round(statistics.median(recovery_ms), 3) if recovery_ms else None,
        "peak_mib": round(max(peak_vals), 3) if peak_vals else None,
        "truncated_max": trunc_max,
        "isolation_mismatches": isolation_mismatches,
        "missing_serial_refs": missing_serial_refs,
        "wave_integrity_errors": wave_integrity_errors,
    }


def summarize_rss_split_records(records: list[dict[str, Any]], *, warm_reset: bool) -> dict[str, Any]:
    peak_vals: list[float] = []
    texts: list[str] = []
    trunc_max = 0
    reset_present_vals: list[bool] = []
    reset_supported_vals: list[bool] = []
    reset_verified_vals: list[bool] = []
    reset_events: list[dict[str, Any]] = []

    for rec in records:
        val = rec.get("warm_peak_mib") if warm_reset else rec.get("peak_mib")
        if val is None:
            val = rec.get("peak_mib")
        if isinstance(val, (int, float)):
            peak_vals.append(float(val))
        if warm_reset:
            ev = rec.get("hwm_reset")
            if isinstance(ev, dict):
                reset_events.append(ev)
                reset_present_vals.append(True)
                reset_supported_vals.append(bool(ev.get("supported")))
                reset_verified_vals.append(bool(ev.get("verified")))
            else:
                reset_present_vals.append(False)
                reset_supported_vals.append(False)
                reset_verified_vals.append(False)
        for ev in rec.get("runs", []):
            if ev.get("phase") == "warm":
                texts.append(str(ev.get("text", "")))
                trunc_max = max(trunc_max, int(ev.get("truncated", 0)))

    norm_texts = sorted({normalize_text(t) for t in texts}) if texts else []
    summary: dict[str, Any] = {
        "groups": len(records),
        "peak_mib": round(max(peak_vals), 3) if peak_vals else None,
        "truncated_max": trunc_max,
        "sample_text": texts[0] if texts else "",
        "norm_text": normalize_text(texts[0]) if texts else "",
        "norm_texts": norm_texts,
        "unique_norm_texts": len(norm_texts),
    }
    if warm_reset:
        summary["hwm_reset_present"] = bool(reset_present_vals) and all(reset_present_vals)
        summary["hwm_reset_supported"] = bool(reset_supported_vals) and all(reset_supported_vals)
        summary["hwm_reset_verified"] = bool(reset_verified_vals) and all(reset_verified_vals)
        if reset_events:
            summary["hwm_reset_events"] = reset_events
    return summary


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _validate_aa_report_invariants(
    aa_report: dict[str, Any],
    *,
    expected_model: str | None = None,
    expected_backend: str | None = None,
    expected_pack_name: str | None = None,
    expected_wav_name: str | None = None,
    expected_baseline_sha256: str | None = None,
    expected_concurrent_wav_names: list[str] | None = None,
    expected_concurrent_budgets: list[int] | None = None,
) -> None:
    if aa_report.get("mode") != "compare":
        raise ValueError("A/A calibration report must be a compare report (baseline vs candidate)")
    probes = aa_report.get("probes")
    if not isinstance(probes, dict):
        raise ValueError(
            "A/A report missing probe identity metadata ('probes'); ordinary A/B reports cannot serve as A/A noise baselines"
        )
    base_sha = probes.get("baseline_sha256")
    cand_sha = probes.get("candidate_sha256")
    if (
        not isinstance(base_sha, str)
        or not base_sha
        or not isinstance(cand_sha, str)
        or not cand_sha
        or base_sha != cand_sha
        or probes.get("is_aa") is not True
    ):
        raise ValueError(
            "A/A report probe identity mismatch (baseline_sha256 must equal candidate_sha256 with is_aa=true); "
            "refusing to use an A/B report as A/A noise baseline"
        )
    if expected_baseline_sha256 is not None and base_sha != expected_baseline_sha256:
        raise ValueError(
            f"A/A report baseline probe SHA-256 mismatch: expected '{expected_baseline_sha256[:12]}', "
            f"got '{base_sha[:12]}'"
        )
    if expected_model is not None and aa_report.get("model") != expected_model:
        raise ValueError(
            f"A/A report model mismatch: expected '{expected_model}', got '{aa_report.get('model')}'"
        )
    if expected_backend is not None and aa_report.get("backend") != expected_backend:
        raise ValueError(
            f"A/A report backend mismatch: expected '{expected_backend}', got '{aa_report.get('backend')}'"
        )
    if expected_pack_name is not None:
        aa_pack = aa_report.get("pack")
        if not isinstance(aa_pack, str) or Path(aa_pack).name != expected_pack_name:
            raise ValueError(
                f"A/A report pack mismatch: expected '{expected_pack_name}', got '{aa_pack}'"
            )
    if expected_wav_name is not None:
        aa_wav = aa_report.get("wav")
        if not isinstance(aa_wav, str) or Path(aa_wav).name != expected_wav_name:
            raise ValueError(
                f"A/A report wav mismatch: expected '{expected_wav_name}', got '{aa_wav}'"
            )
    if aa_report.get("concurrent"):
        if expected_concurrent_wav_names is not None:
            aa_conc_wavs = aa_report.get("concurrent_wavs")
            if (
                not isinstance(aa_conc_wavs, list)
                or not aa_conc_wavs
                or not all(isinstance(p, str) and p for p in aa_conc_wavs)
                or [Path(p).name for p in aa_conc_wavs] != list(expected_concurrent_wav_names)
            ):
                raise ValueError(
                    f"A/A report concurrent_wavs mismatch: expected {list(expected_concurrent_wav_names)}, "
                    f"got {aa_conc_wavs}"
                )
        if expected_concurrent_budgets is not None:
            aa_conc_budgets = aa_report.get("concurrent_budgets")
            if (
                not isinstance(aa_conc_budgets, list)
                or not aa_conc_budgets
                or not all(isinstance(b, int) and not isinstance(b, bool) for b in aa_conc_budgets)
                or aa_conc_budgets != list(expected_concurrent_budgets)
            ):
                raise ValueError(
                    f"A/A report concurrent_budgets mismatch: expected {list(expected_concurrent_budgets)}, "
                    f"got {aa_conc_budgets}"
                )
    # Reject A/A reports that themselves suffered hard failures (crashes, isolation mismatches,
    # cancel failures, truncation drift, or failed Linux HWM reset).
    for sec in ("serial", "rss_cold", "rss_warm"):
        for key, cell in aa_report.get(sec, {}).items():
            for arm_name in ("baseline", "candidate"):
                arm = cell.get(arm_name) or {}
                if arm.get("unique_norm_texts", 1) > 1:
                    raise ValueError(f"A/A report invalid: {sec}/{key} {arm_name} transcript varied")
                if sec == "rss_warm" and arm.get("hwm_reset_supported") and not arm.get("hwm_reset_verified"):
                    raise ValueError(f"A/A report invalid: rss_warm/{key} {arm_name} HWM reset failed")
            b, c = cell.get("baseline") or {}, cell.get("candidate") or {}
            if b.get("truncated_max", 0) != c.get("truncated_max", 0):
                raise ValueError(f"A/A report invalid: {sec}/{key} truncation differed in A/A")
    for key, blk in aa_report.get("cancel", {}).items():
        for arm_name in ("baseline", "candidate"):
            arm = blk.get(arm_name) or {}
            if arm.get("cancel_failures", 0) > 0:
                raise ValueError(f"A/A report invalid: cancel/{key} {arm_name} had cancel failure(s)")
    for key, blk in aa_report.get("concurrent", {}).items():
        for arm_name in ("baseline", "candidate"):
            arm = blk.get(arm_name) or {}
            if arm.get("cancel_failures", 0) > 0:
                raise ValueError(f"A/A report invalid: concurrent/{key} {arm_name} had cancel failure(s)")
            if arm.get("isolation_mismatches"):
                raise ValueError(f"A/A report invalid: concurrent/{key} {arm_name} had isolation mismatch")
            if arm.get("missing_serial_refs"):
                raise ValueError(f"A/A report invalid: concurrent/{key} {arm_name} missing serial_ref")
            if arm.get("wave_integrity_errors"):
                raise ValueError(
                    f"A/A report invalid: concurrent/{key} {arm_name} had wave integrity error"
                )


def extract_aa_noise_envelope(
    aa_report: dict[str, Any],
    *,
    expected_model: str | None = None,
    expected_backend: str | None = None,
    expected_pack_name: str | None = None,
    expected_wav_name: str | None = None,
    expected_baseline_sha256: str | None = None,
    expected_concurrent_wav_names: list[str] | None = None,
    expected_concurrent_budgets: list[int] | None = None,
) -> dict[str, Any]:
    """Extract per-cell (topology/budget/lane/metric) empirical noise bounds from an A/A report."""
    _validate_aa_report_invariants(
        aa_report,
        expected_model=expected_model,
        expected_backend=expected_backend,
        expected_pack_name=expected_pack_name,
        expected_wav_name=expected_wav_name,
        expected_baseline_sha256=expected_baseline_sha256,
        expected_concurrent_wav_names=expected_concurrent_wav_names,
        expected_concurrent_budgets=expected_concurrent_budgets,
    )
    by_scope: dict[str, dict[str, float]] = {}

    def set_metric(scope: str, metric: str, value: float, ndigits: int) -> None:
        by_scope.setdefault(scope, {})[metric] = round(abs(float(value)), ndigits)

    def add_mem(scope: str, base_mib: Any, cand_mib: Any) -> None:
        if isinstance(base_mib, (int, float)) and isinstance(cand_mib, (int, float)):
            set_metric(scope, "mem_mib", float(cand_mib) - float(base_mib), 3)

    for cell_key, cell in aa_report.get("serial", {}).items():
        scope = f"serial:{cell_key}"
        b, c = cell.get("baseline") or {}, cell.get("candidate") or {}
        add_mem(scope, b.get("peak_mib"), c.get("peak_mib"))
        bm, cm = b.get("warm_median_ms"), c.get("warm_median_ms")
        if isinstance(bm, (int, float)) and isinstance(cm, (int, float)) and bm > 0:
            set_metric(scope, "latency_reg_pct", _rel_reg_pct(float(bm), float(cm)), 2)

    for sec in ("rss_cold", "rss_warm"):
        for cell_key, cell in aa_report.get(sec, {}).items():
            b, c = cell.get("baseline") or {}, cell.get("candidate") or {}
            add_mem(f"{sec}:{cell_key}", b.get("peak_mib"), c.get("peak_mib"))

    for key, blk in aa_report.get("cancel", {}).items():
        scope = f"cancel:{key}"
        b, c = blk.get("baseline") or {}, blk.get("candidate") or {}
        add_mem(scope, b.get("peak_mib"), c.get("peak_mib"))
        bm, cm = b.get("cancel_median_ms"), c.get("cancel_median_ms")
        if isinstance(bm, (int, float)) and isinstance(cm, (int, float)):
            set_metric(scope, "cancel_ms", float(cm) - float(bm), 3)

    for key, blk in aa_report.get("concurrent", {}).items():
        scope = f"concurrent:{key}"
        b, c = blk.get("baseline") or {}, blk.get("candidate") or {}
        add_mem(scope, b.get("peak_mib"), c.get("peak_mib"))
        bm, cm = b.get("cancel_median_ms"), c.get("cancel_median_ms")
        if isinstance(bm, (int, float)) and isinstance(cm, (int, float)):
            set_metric(scope, "cancel_ms", float(cm) - float(bm), 3)
        bn_mk, cn_mk = b.get("normal_wave_makespan_median_ms"), c.get("normal_wave_makespan_median_ms")
        if isinstance(bn_mk, (int, float)) and isinstance(cn_mk, (int, float)) and bn_mk > 0:
            set_metric(
                f"{scope}:normal_wave",
                "makespan_reg_pct",
                _rel_reg_pct(float(bn_mk), float(cn_mk)),
                2,
            )
        bn, cn = b.get("normal_median_ms"), c.get("normal_median_ms")
        if isinstance(bn, (int, float)) and isinstance(cn, (int, float)) and bn > 0:
            set_metric(f"{scope}:normal", "median_reg_pct", _rel_reg_pct(float(bn), float(cn)), 2)
        bc_mk, cc_mk = b.get("cancel_wave_makespan_median_ms"), c.get("cancel_wave_makespan_median_ms")
        if isinstance(bc_mk, (int, float)) and isinstance(cc_mk, (int, float)) and bc_mk > 0:
            set_metric(
                f"{scope}:cancel_wave",
                "makespan_reg_pct",
                _rel_reg_pct(float(bc_mk), float(cc_mk)),
                2,
            )
        bs, cs = b.get("sibling_median_ms"), c.get("sibling_median_ms")
        if isinstance(bs, (int, float)) and isinstance(cs, (int, float)) and bs > 0:
            set_metric(f"{scope}:sibling", "median_reg_pct", _rel_reg_pct(float(bs), float(cs)), 2)
        for field, suffix in (
            ("normal_by_lane_median_ms", "normal"),
            ("sibling_by_lane_median_ms", "sibling"),
        ):
            bmap, cmap = b.get(field) or {}, c.get(field) or {}
            for lk, bv in bmap.items():
                cv = cmap.get(lk)
                if isinstance(bv, (int, float)) and isinstance(cv, (int, float)) and bv > 0:
                    set_metric(
                        f"{scope}:lane{lk}:{suffix}",
                        "lane_reg_pct",
                        _rel_reg_pct(float(bv), float(cv)),
                        2,
                    )
        for field, suffix in (
            ("normal_by_lane_max_ms", "normal"),
            ("sibling_by_lane_max_ms", "sibling"),
        ):
            bmap, cmap = b.get(field) or {}, c.get(field) or {}
            for lk, bv in bmap.items():
                cv = cmap.get(lk)
                if isinstance(bv, (int, float)) and isinstance(cv, (int, float)) and bv > 0:
                    set_metric(
                        f"{scope}:lane{lk}:{suffix}_tail",
                        "lane_tail_reg_pct",
                        _rel_reg_pct(float(bv), float(cv)),
                        2,
                    )

    if not by_scope:
        raise ValueError("A/A calibration report contains no comparable baseline/candidate cells")

    return {
        "probes": aa_report["probes"],
        "model": aa_report.get("model"),
        "backend": aa_report.get("backend"),
        "concurrent_wavs": aa_report.get("concurrent_wavs"),
        "concurrent_budgets": aa_report.get("concurrent_budgets"),
        "by_scope": by_scope,
    }


def evaluate_gate(
    report: dict[str, Any],
    budgets: GateBudgets,
    *,
    aa_noise: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate candidate vs baseline against the approved product boundaries."""
    hard_failures: list[str] = []
    continuous_breaches: list[dict[str, Any]] = []
    warnings: list[str] = []
    comparisons: dict[str, Any] = {}

    conc_cycles = report.get("concurrent_cycles")
    retest_hypothesis = report.get("retest_hypothesis")
    if (
        isinstance(conc_cycles, int)
        and conc_cycles > budgets.default_max_concurrent_cycles
        and not retest_hypothesis
    ):
        warnings.append(
            f"concurrent_cycles={conc_cycles} exceeds default limit "
            f"{budgets.default_max_concurrent_cycles} without --retest-hypothesis"
        )

    stop_policy = {
        "default_max_concurrent_cycles": budgets.default_max_concurrent_cycles,
        "max_retests_without_new_hypothesis": 1,
        "aa_noise_multiplier": budgets.aa_noise_multiplier,
        "protection_mode": budgets.protection_mode,
        "retest_hypothesis": retest_hypothesis,
    }

    host_os = str(report.get("host_os") or platform.system()).lower()

    if report.get("mode") == "baseline_only":
        # Still check hard invariants on baseline self-consistency (truncation, cancel/isolation failures).
        for cell_key, cell in report.get("serial", {}).items():
            cand = cell.get("candidate", {})
            if cand.get("unique_norm_texts", 1) > 1:
                warnings.append(f"{cell_key}: baseline text varied across repeats")
        for sec in ("rss_cold", "rss_warm"):
            for cell_key, cell in report.get(sec, {}).items():
                cand = cell.get("candidate", {})
                if cand.get("unique_norm_texts", 1) > 1:
                    warnings.append(f"{sec}/{cell_key}: baseline text varied across repeats")
                if sec == "rss_warm":
                    if not cand.get("hwm_reset_present"):
                        hard_failures.append(
                            f"rss_warm/{cell_key}: missing hwm_reset event (use updated perf_gate_probe or --skip-rss-split)"
                        )
                    elif host_os == "linux" and not (
                        cand.get("hwm_reset_supported") and cand.get("hwm_reset_verified")
                    ):
                        hard_failures.append(
                            f"rss_warm/{cell_key}: Linux post-warmup HWM reset not verified"
                        )
                    elif cand.get("hwm_reset_supported") and not cand.get("hwm_reset_verified"):
                        hard_failures.append(f"rss_warm/{cell_key}: post-warmup HWM reset verification failed")
                    elif not cand.get("hwm_reset_supported"):
                        warnings.append(
                            f"rss_warm/{cell_key}: post-warmup HWM reset unsupported on {host_os}; warm peak includes warmup"
                        )
        for key, blk in report.get("cancel", {}).items():
            c = blk.get("candidate", {})
            if c.get("cancel_failures", 0) > 0:
                hard_failures.append(f"cancel/{key}: {c['cancel_failures']} cancel failure(s)")
            if c.get("cancel_count", 0) == 0:
                hard_failures.append(f"cancel/{key}: no successful cancel events recorded")
            if c.get("recovery_count", 0) == 0:
                hard_failures.append(f"cancel/{key}: no recovery events recorded")
        for key, blk in report.get("concurrent", {}).items():
            c = blk.get("candidate", {})
            if c.get("cancel_failures", 0) > 0:
                hard_failures.append(f"concurrent/{key}: {c['cancel_failures']} cancel failure(s)")
            if c.get("missing_serial_refs"):
                hard_failures.append(
                    f"concurrent/{key}: missing serial_ref ({c['missing_serial_refs'][0]})"
                )
            if c.get("isolation_mismatches"):
                hard_failures.append(
                    f"concurrent/{key}: isolation mismatch ({len(c['isolation_mismatches'])})"
                )
            if c.get("wave_integrity_errors"):
                hard_failures.append(
                    f"concurrent/{key}: wave integrity error ({c['wave_integrity_errors'][0]})"
                )
            if c.get("normal_count", 0) == 0:
                hard_failures.append(f"concurrent/{key}: no concurrent_normal cycle observed")
            if c.get("recovery_count", 0) == 0:
                hard_failures.append(f"concurrent/{key}: no post-concurrency recovery recorded")
        return {
            "passed": not hard_failures,
            "verdict": "BASELINE_OK" if not hard_failures else "FAIL",
            "stop_decision": "BASELINE_OK" if not hard_failures else "FAIL_FIX_OR_REJECT",
            "failures": hard_failures,
            "inconclusive_within_aa_noise": [],
            "warnings": warnings,
            "aa_noise": aa_noise,
            "stop_policy": stop_policy,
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
            hard_failures.append(
                f"serial/{cell_key}: truncation increased ({base['truncated_max']} -> {cand['truncated_max']})"
            )
        if cand.get("unique_norm_texts", 1) > 1:
            hard_failures.append(
                f"serial/{cell_key}: candidate transcript varied across repeats ({cand['unique_norm_texts']} variants)"
            )
        base_norms = base.get("norm_texts") or [base.get("norm_text", "")]
        cand_norms = cand.get("norm_texts") or [cand.get("norm_text", "")]
        if cand_norms != base_norms and not budgets.allow_q8_bounded:
            hard_failures.append(f"serial/{cell_key}: normalized transcript diverged from baseline")

        if budgets.protection_mode and base["warm_median_ms"] > 0:
            reg_pct = _rel_reg_pct(base["warm_median_ms"], cand["warm_median_ms"])
            if _exceeds_rel_pct(
                base["warm_median_ms"], cand["warm_median_ms"], budgets.protection_serial_max_reg_pct
            ):
                continuous_breaches.append(
                    {
                        "scope": f"serial:{cell_key}",
                        "metric": "latency_reg_pct",
                        "observed": round(reg_pct, 2),
                        "budget": round(budgets.protection_serial_max_reg_pct, 2),
                        "message": (
                            f"serial/{cell_key}: protection serial latency regressed +{reg_pct:.2f}% "
                            f"(base={base['warm_median_ms']:.1f}ms, cand={cand['warm_median_ms']:.1f}ms, "
                            f"budget <=+{budgets.protection_serial_max_reg_pct:.1f}%)"
                        ),
                    }
                )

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

    # Check memory budget across serial, rss_cold, rss_warm, cancel, and concurrent blocks.
    def check_memory(scope: str, base_mib: float | None, cand_mib: float | None) -> None:
        if base_mib is None or cand_mib is None:
            return
        delta = cand_mib - base_mib
        if not budgets.protection_mode and best_primary_speedup >= budgets.mem_tradeoff_min_speedup_pct:
            allowed = max(
                budgets.mem_tradeoff_abs_mib,
                base_mib * (budgets.mem_tradeoff_rel_pct / 100.0),
            )
        else:
            allowed = budgets.mem_strict_abs_mib
        if delta > allowed:
            continuous_breaches.append(
                {
                    "scope": scope,
                    "metric": "mem_mib",
                    "observed": round(delta, 3),
                    "budget": round(allowed, 3),
                    "message": (
                        f"memory/{scope}: peak RSS +{delta:.2f} MiB exceeds budget +{allowed:.2f} MiB "
                        f"(base={base_mib:.1f}, cand={cand_mib:.1f}, best_speedup={best_primary_speedup:.2f}%)"
                    ),
                }
            )

    for cell_key, cell in report.get("serial", {}).items():
        check_memory(
            f"serial:{cell_key}",
            cell["baseline"].get("peak_mib"),
            cell["candidate"].get("peak_mib"),
        )

    # 1b. Independent cold peak & post-warmup reset warm peak RSS checks.
    for sec in ("rss_cold", "rss_warm"):
        sec_comps: dict[str, Any] = {}
        for cell_key, cell in report.get(sec, {}).items():
            base = cell["baseline"]
            cand = cell["candidate"]
            if cand["truncated_max"] > base["truncated_max"]:
                hard_failures.append(
                    f"{sec}/{cell_key}: truncation increased ({base['truncated_max']} -> {cand['truncated_max']})"
                )
            if cand.get("unique_norm_texts", 1) > 1:
                hard_failures.append(
                    f"{sec}/{cell_key}: candidate transcript varied across repeats ({cand['unique_norm_texts']} variants)"
                )
            base_norms = base.get("norm_texts") or [base.get("norm_text", "")]
            cand_norms = cand.get("norm_texts") or [cand.get("norm_text", "")]
            if cand_norms != base_norms and not budgets.allow_q8_bounded:
                hard_failures.append(f"{sec}/{cell_key}: normalized transcript diverged from baseline")
            if sec == "rss_warm":
                for arm_name, arm_blk in (("baseline", base), ("candidate", cand)):
                    if not arm_blk.get("hwm_reset_present"):
                        hard_failures.append(
                            f"rss_warm/{cell_key}: {arm_name} missing hwm_reset event "
                            "(use updated perf_gate_probe or --skip-rss-split)"
                        )
                    elif host_os == "linux" and not (
                        arm_blk.get("hwm_reset_supported") and arm_blk.get("hwm_reset_verified")
                    ):
                        hard_failures.append(
                            f"rss_warm/{cell_key}: {arm_name} Linux post-warmup HWM reset not verified"
                        )
                    elif arm_blk.get("hwm_reset_supported") and not arm_blk.get("hwm_reset_verified"):
                        hard_failures.append(
                            f"rss_warm/{cell_key}: {arm_name} post-warmup HWM reset verification failed"
                        )
                if base.get("hwm_reset_present") and cand.get("hwm_reset_present"):
                    if (
                        base.get("hwm_reset_supported") != cand.get("hwm_reset_supported")
                        or base.get("hwm_reset_verified") != cand.get("hwm_reset_verified")
                    ):
                        hard_failures.append(
                            f"rss_warm/{cell_key}: asymmetric post-warmup HWM reset between baseline and candidate"
                        )
                    elif host_os != "linux" and not (
                        base.get("hwm_reset_supported") and cand.get("hwm_reset_supported")
                    ):
                        warnings.append(
                            f"rss_warm/{cell_key}: post-warmup HWM reset unsupported on {host_os}; warm peak includes warmup"
                        )
            mem_delta = None
            if base.get("peak_mib") is not None and cand.get("peak_mib") is not None:
                mem_delta = round(cand["peak_mib"] - base["peak_mib"], 3)
            sec_comps[cell_key] = {
                "base_peak_mib": base.get("peak_mib"),
                "cand_peak_mib": cand.get("peak_mib"),
                "mem_delta_mib": mem_delta,
                "norm_identical": base_norms == cand_norms,
            }
            if sec == "rss_warm":
                sec_comps[cell_key]["hwm_reset_verified"] = bool(
                    base.get("hwm_reset_verified") and cand.get("hwm_reset_verified")
                )
            check_memory(f"{sec}:{cell_key}", base.get("peak_mib"), cand.get("peak_mib"))
        if sec_comps:
            comparisons[sec] = sec_comps

    # 2. Serial timed cancellation & recovery budget.
    cancel_comparisons: dict[str, Any] = {}
    for key, blk in report.get("cancel", {}).items():
        base = blk["baseline"]
        cand = blk["candidate"]
        if cand["cancel_failures"] > 0:
            hard_failures.append(f"cancel/{key}: {cand['cancel_failures']} cancel failure(s)")
            continue
        if cand.get("cancel_count", 0) == 0 or base.get("cancel_count", 0) == 0:
            hard_failures.append(f"cancel/{key}: missing cancel measurements")
            continue
        if cand.get("recovery_count", 0) == 0 or base.get("recovery_count", 0) == 0:
            hard_failures.append(f"cancel/{key}: missing recovery measurements")
            continue
        if cand["truncated_max"] > base["truncated_max"]:
            hard_failures.append(f"cancel/{key}: recovery truncation increased")
        if cand["norm_texts"] != base["norm_texts"] and not budgets.allow_q8_bounded:
            hard_failures.append(f"cancel/{key}: recovery transcript diverged from baseline")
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
                msg = (
                    f"cancel/{key}: median {cand['cancel_median_ms']:.2f}ms "
                    f"(delta +{delta_med:.2f}ms) exceeds budget "
                    f"(abs<={budgets.serial_cancel_abs_ms}ms or delta<={budgets.serial_cancel_delta_ms}ms)"
                )
                # Crossing the absolute ceiling from a compliant baseline is never softened by delta noise.
                if base["cancel_median_ms"] <= budgets.serial_cancel_abs_ms:
                    hard_failures.append(msg)
                else:
                    continuous_breaches.append(
                        {
                            "scope": f"cancel:{key}",
                            "metric": "cancel_ms",
                            "observed": round(delta_med, 3),
                            "budget": round(budgets.serial_cancel_delta_ms, 3),
                            "message": msg,
                        }
                    )
            if (
                cand["cancel_max_ms"] > budgets.serial_cancel_tail_abs_ms
                and delta_max > budgets.serial_cancel_tail_delta_ms
            ):
                hard_failures.append(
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
            hard_failures.append(f"concurrent/{key}: {cand['cancel_failures']} cancel failure(s)")
        if cand.get("missing_serial_refs"):
            hard_failures.append(
                f"concurrent/{key}: missing serial_ref ({cand['missing_serial_refs'][0]})"
            )
        if cand["isolation_mismatches"]:
            hard_failures.append(
                f"concurrent/{key}: isolation mismatch ({cand['isolation_mismatches'][0]})"
            )
        if base.get("wave_integrity_errors"):
            hard_failures.append(
                f"concurrent/{key}: baseline wave integrity error ({base['wave_integrity_errors'][0]})"
            )
        if cand.get("wave_integrity_errors"):
            hard_failures.append(
                f"concurrent/{key}: candidate wave integrity error ({cand['wave_integrity_errors'][0]})"
            )
        if cand.get("recovery_count", 0) == 0:
            hard_failures.append(f"concurrent/{key}: missing post-concurrency recovery run")
        if cand["truncated_max"] > base["truncated_max"]:
            hard_failures.append(f"concurrent/{key}: truncation increased under concurrency")

        entry: dict[str, Any] = {}
        if (base.get("cancel_count", 0) > 0) != (cand.get("cancel_count", 0) > 0):
            hard_failures.append(f"concurrent/{key}: mismatched concurrent cancel event coverage")
        if base["cancel_median_ms"] is not None and cand["cancel_median_ms"] is not None:
            delta_med = cand["cancel_median_ms"] - base["cancel_median_ms"]
            entry.update(
                {
                    "base_cancel_median_ms": base["cancel_median_ms"],
                    "cand_cancel_median_ms": cand["cancel_median_ms"],
                    "delta_cancel_median_ms": round(delta_med, 3),
                }
            )
            # Absolute ceiling breaches are hard failures and never waived by A/A delta noise.
            if cand["cancel_median_ms"] > budgets.conc_cancel_abs_ms:
                hard_failures.append(
                    f"concurrent/{key}: cancel median {cand['cancel_median_ms']:.2f}ms "
                    f"(delta +{delta_med:.2f}ms) exceeds absolute ceiling "
                    f"(abs<={budgets.conc_cancel_abs_ms}ms)"
                )
            if delta_med > budgets.conc_cancel_delta_ms:
                continuous_breaches.append(
                    {
                        "scope": f"concurrent:{key}",
                        "metric": "cancel_ms",
                        "observed": round(delta_med, 3),
                        "budget": round(budgets.conc_cancel_delta_ms, 3),
                        "message": (
                            f"concurrent/{key}: cancel median {cand['cancel_median_ms']:.2f}ms "
                            f"(delta +{delta_med:.2f}ms) exceeds delta budget "
                            f"(delta<={budgets.conc_cancel_delta_ms}ms)"
                        ),
                    }
                )
        # Evaluate normal waves and cancel waves separately:
        # 1) per-wave makespan approximation (max surviving engine_ms per wave) <= +10%,
        # 2) aggregate request median <= +10%,
        # 3) per-lane median regression guard:
        #    - in --protection-mode (already-migrated models), keep strict <= +10% per-lane protection,
        #    - otherwise apply independent single-lane anti-starvation ceiling <= +100% (2.0x baseline),
        # 4) independent extreme single-request tail anomaly guard (>+200% AND >+1000ms vs baseline max).
        lane_reg_limit = (
            budgets.conc_normal_max_reg_pct
            if budgets.protection_mode
            else budgets.conc_lane_max_reg_pct
        )
        lane_guard_label = "protection budget" if budgets.protection_mode else "starvation guard"

        if cand.get("normal_count", 0) == 0 or base.get("normal_count", 0) == 0:
            hard_failures.append(
                f"concurrent/{key}: missing concurrent_normal cycle (set --concurrent-cycles >= 2)"
            )
        else:
            b_norm_mk = base.get("normal_wave_makespan_median_ms")
            c_norm_mk = cand.get("normal_wave_makespan_median_ms")
            if b_norm_mk is None or c_norm_mk is None:
                hard_failures.append(f"concurrent/{key}: missing normal_wave_makespan_median_ms")
            elif b_norm_mk > 0:
                mk_reg_pct = _rel_reg_pct(b_norm_mk, c_norm_mk)
                entry.update(
                    {
                        "base_normal_wave_makespan_median_ms": b_norm_mk,
                        "cand_normal_wave_makespan_median_ms": c_norm_mk,
                        "normal_wave_makespan_delta_pct": round(mk_reg_pct, 2),
                    }
                )
                if _exceeds_rel_pct(b_norm_mk, c_norm_mk, budgets.conc_normal_max_reg_pct):
                    continuous_breaches.append(
                        {
                            "scope": f"concurrent:{key}:normal_wave",
                            "metric": "makespan_reg_pct",
                            "observed": round(mk_reg_pct, 2),
                            "budget": round(budgets.conc_normal_max_reg_pct, 2),
                            "message": (
                                f"concurrent/{key}: normal-wave makespan regressed +{mk_reg_pct:.2f}% "
                                f"(base={b_norm_mk:.1f}ms, cand={c_norm_mk:.1f}ms, "
                                f"budget <=+{budgets.conc_normal_max_reg_pct:.1f}%)"
                            ),
                        }
                    )
        if (
            base.get("normal_median_ms") is not None
            and cand.get("normal_median_ms") is not None
            and base["normal_median_ms"] > 0
        ):
            reg_pct = _rel_reg_pct(base["normal_median_ms"], cand["normal_median_ms"])
            entry.update(
                {
                    "base_normal_median_ms": base["normal_median_ms"],
                    "cand_normal_median_ms": cand["normal_median_ms"],
                    "normal_latency_delta_pct": round(reg_pct, 2),
                }
            )
            if _exceeds_rel_pct(
                base["normal_median_ms"], cand["normal_median_ms"], budgets.conc_normal_max_reg_pct
            ):
                continuous_breaches.append(
                    {
                        "scope": f"concurrent:{key}:normal",
                        "metric": "median_reg_pct",
                        "observed": round(reg_pct, 2),
                        "budget": round(budgets.conc_normal_max_reg_pct, 2),
                        "message": (
                            f"concurrent/{key}: normal-wave aggregate median regressed +{reg_pct:.2f}% "
                            f"(base={base['normal_median_ms']:.1f}ms, cand={cand['normal_median_ms']:.1f}ms, "
                            f"budget <=+{budgets.conc_normal_max_reg_pct:.1f}%)"
                        ),
                    }
                )
        lane_normal_deltas: dict[str, float] = {}
        base_lanes = base.get("normal_by_lane_median_ms") or {}
        cand_lanes = cand.get("normal_by_lane_median_ms") or {}
        if set(base_lanes.keys()) != set(cand_lanes.keys()):
            hard_failures.append(
                f"concurrent/{key}: mismatched normal-wave lane coverage "
                f"(base={sorted(base_lanes.keys())}, cand={sorted(cand_lanes.keys())})"
            )
        for lane_key, b_ms in base_lanes.items():
            c_ms = cand_lanes.get(lane_key)
            if c_ms is not None and b_ms > 0:
                reg_pct = _rel_reg_pct(b_ms, c_ms)
                lane_normal_deltas[lane_key] = round(reg_pct, 2)
                if _exceeds_rel_pct(b_ms, c_ms, lane_reg_limit):
                    continuous_breaches.append(
                        {
                            "scope": f"concurrent:{key}:lane{lane_key}:normal",
                            "metric": "lane_reg_pct",
                            "observed": round(reg_pct, 2),
                            "budget": round(lane_reg_limit, 2),
                            "message": (
                                f"concurrent/{key}: lane {lane_key} normal-wave latency "
                                f"regressed +{reg_pct:.2f}% (base={b_ms:.1f}ms, cand={c_ms:.1f}ms, "
                                f"{lane_guard_label} <=+{lane_reg_limit:.1f}%)"
                            ),
                        }
                    )
        if lane_normal_deltas:
            entry["normal_by_lane_delta_pct"] = lane_normal_deltas

        base_norm_max = base.get("normal_by_lane_max_ms") or {}
        cand_norm_max = cand.get("normal_by_lane_max_ms") or {}
        if base_lanes and (not base_norm_max or not cand_norm_max):
            hard_failures.append(f"concurrent/{key}: missing normal_by_lane_max_ms")
        else:
            lane_normal_max_deltas: dict[str, float] = {}
            for lane_key, b_max in base_norm_max.items():
                c_max = cand_norm_max.get(lane_key)
                if c_max is not None and b_max > 0:
                    tail_reg_pct = _rel_reg_pct(b_max, c_max)
                    lane_normal_max_deltas[lane_key] = round(tail_reg_pct, 2)
                    if _exceeds_rel_pct(
                        b_max, c_max, budgets.conc_lane_tail_max_reg_pct
                    ) and _exceeds_abs_delta(
                        b_max, c_max, budgets.conc_lane_tail_min_delta_ms
                    ):
                        continuous_breaches.append(
                            {
                                "scope": f"concurrent:{key}:lane{lane_key}:normal_tail",
                                "metric": "lane_tail_reg_pct",
                                "observed": round(tail_reg_pct, 2),
                                "budget": round(budgets.conc_lane_tail_max_reg_pct, 2),
                                "message": (
                                    f"concurrent/{key}: lane {lane_key} normal-wave max tail "
                                    f"regressed +{tail_reg_pct:.2f}% (base={b_max:.1f}ms, "
                                    f"cand={c_max:.1f}ms, extreme tail guard <=+{budgets.conc_lane_tail_max_reg_pct:.1f}% "
                                    f"or delta<=+{budgets.conc_lane_tail_min_delta_ms:.0f}ms)"
                                ),
                            }
                        )
            if lane_normal_max_deltas:
                entry["normal_by_lane_max_delta_pct"] = lane_normal_max_deltas

        base_has_sib = base.get("sibling_median_ms") is not None
        cand_has_sib = cand.get("sibling_median_ms") is not None
        if base_has_sib != cand_has_sib:
            hard_failures.append(f"concurrent/{key}: mismatched cancel-wave sibling coverage")
        elif base_has_sib and cand_has_sib:
            b_canc_mk = base.get("cancel_wave_makespan_median_ms")
            c_canc_mk = cand.get("cancel_wave_makespan_median_ms")
            if b_canc_mk is None or c_canc_mk is None:
                hard_failures.append(f"concurrent/{key}: missing cancel_wave_makespan_median_ms")
            elif b_canc_mk > 0:
                cmk_reg_pct = _rel_reg_pct(b_canc_mk, c_canc_mk)
                entry.update(
                    {
                        "base_cancel_wave_makespan_median_ms": b_canc_mk,
                        "cand_cancel_wave_makespan_median_ms": c_canc_mk,
                        "cancel_wave_makespan_delta_pct": round(cmk_reg_pct, 2),
                    }
                )
                if _exceeds_rel_pct(b_canc_mk, c_canc_mk, budgets.conc_normal_max_reg_pct):
                    continuous_breaches.append(
                        {
                            "scope": f"concurrent:{key}:cancel_wave",
                            "metric": "makespan_reg_pct",
                            "observed": round(cmk_reg_pct, 2),
                            "budget": round(budgets.conc_normal_max_reg_pct, 2),
                            "message": (
                                f"concurrent/{key}: cancel-wave makespan regressed +{cmk_reg_pct:.2f}% "
                                f"(base={b_canc_mk:.1f}ms, cand={c_canc_mk:.1f}ms, "
                                f"budget <=+{budgets.conc_normal_max_reg_pct:.1f}%)"
                            ),
                        }
                    )
            if base["sibling_median_ms"] > 0:
                sib_reg_pct = _rel_reg_pct(base["sibling_median_ms"], cand["sibling_median_ms"])
                entry.update(
                    {
                        "base_sibling_median_ms": base["sibling_median_ms"],
                        "cand_sibling_median_ms": cand["sibling_median_ms"],
                        "sibling_latency_delta_pct": round(sib_reg_pct, 2),
                    }
                )
                if _exceeds_rel_pct(
                    base["sibling_median_ms"],
                    cand["sibling_median_ms"],
                    budgets.conc_normal_max_reg_pct,
                ):
                    continuous_breaches.append(
                        {
                            "scope": f"concurrent:{key}:sibling",
                            "metric": "median_reg_pct",
                            "observed": round(sib_reg_pct, 2),
                            "budget": round(budgets.conc_normal_max_reg_pct, 2),
                            "message": (
                                f"concurrent/{key}: cancel-wave aggregate sibling median regressed +{sib_reg_pct:.2f}% "
                                f"(base={base['sibling_median_ms']:.1f}ms, cand={cand['sibling_median_ms']:.1f}ms, "
                                f"budget <=+{budgets.conc_normal_max_reg_pct:.1f}%)"
                            ),
                        }
                    )
        lane_sib_deltas: dict[str, float] = {}
        base_sib_lanes = base.get("sibling_by_lane_median_ms") or {}
        cand_sib_lanes = cand.get("sibling_by_lane_median_ms") or {}
        if set(base_sib_lanes.keys()) != set(cand_sib_lanes.keys()):
            hard_failures.append(
                f"concurrent/{key}: mismatched cancel-wave sibling lane coverage "
                f"(base={sorted(base_sib_lanes.keys())}, cand={sorted(cand_sib_lanes.keys())})"
            )
        for lane_key, b_ms in base_sib_lanes.items():
            c_ms = cand_sib_lanes.get(lane_key)
            if c_ms is not None and b_ms > 0:
                reg_pct = _rel_reg_pct(b_ms, c_ms)
                lane_sib_deltas[lane_key] = round(reg_pct, 2)
                if _exceeds_rel_pct(b_ms, c_ms, lane_reg_limit):
                    continuous_breaches.append(
                        {
                            "scope": f"concurrent:{key}:lane{lane_key}:sibling",
                            "metric": "lane_reg_pct",
                            "observed": round(reg_pct, 2),
                            "budget": round(lane_reg_limit, 2),
                            "message": (
                                f"concurrent/{key}: lane {lane_key} cancel-wave sibling latency "
                                f"regressed +{reg_pct:.2f}% (base={b_ms:.1f}ms, cand={c_ms:.1f}ms, "
                                f"{lane_guard_label} <=+{lane_reg_limit:.1f}%)"
                            ),
                        }
                    )
        if lane_sib_deltas:
            entry["sibling_by_lane_delta_pct"] = lane_sib_deltas

        base_sib_max = base.get("sibling_by_lane_max_ms") or {}
        cand_sib_max = cand.get("sibling_by_lane_max_ms") or {}
        if base_sib_lanes and (not base_sib_max or not cand_sib_max):
            hard_failures.append(f"concurrent/{key}: missing sibling_by_lane_max_ms")
        else:
            lane_sib_max_deltas: dict[str, float] = {}
            for lane_key, b_max in base_sib_max.items():
                c_max = cand_sib_max.get(lane_key)
                if c_max is not None and b_max > 0:
                    tail_reg_pct = _rel_reg_pct(b_max, c_max)
                    lane_sib_max_deltas[lane_key] = round(tail_reg_pct, 2)
                    if _exceeds_rel_pct(
                        b_max, c_max, budgets.conc_lane_tail_max_reg_pct
                    ) and _exceeds_abs_delta(
                        b_max, c_max, budgets.conc_lane_tail_min_delta_ms
                    ):
                        continuous_breaches.append(
                            {
                                "scope": f"concurrent:{key}:lane{lane_key}:sibling_tail",
                                "metric": "lane_tail_reg_pct",
                                "observed": round(tail_reg_pct, 2),
                                "budget": round(budgets.conc_lane_tail_max_reg_pct, 2),
                                "message": (
                                    f"concurrent/{key}: lane {lane_key} cancel-wave sibling max tail "
                                    f"regressed +{tail_reg_pct:.2f}% (base={b_max:.1f}ms, "
                                    f"cand={c_max:.1f}ms, extreme tail guard <=+{budgets.conc_lane_tail_max_reg_pct:.1f}% "
                                    f"or delta<=+{budgets.conc_lane_tail_min_delta_ms:.0f}ms)"
                                ),
                            }
                        )
            if lane_sib_max_deltas:
                entry["sibling_by_lane_max_delta_pct"] = lane_sib_max_deltas
        conc_comparisons[key] = entry
        check_memory(f"concurrent:{key}", base.get("peak_mib"), cand.get("peak_mib"))
    comparisons["concurrent"] = conc_comparisons

    # 4. Optional QA manifest WER/CER checks.
    qa_comparisons: dict[str, Any] = {}
    for clip_id, blk in report.get("qa", {}).items():
        base = blk["baseline"]
        cand = blk["candidate"]
        if cand["truncated"] > base["truncated"]:
            hard_failures.append(f"qa/{clip_id}: truncation increased")
        lang = blk.get("lang", "en")
        is_char = lang.lower().startswith(("zh", "cmn", "ja", "yue"))
        rate_delta = None
        if base.get("error_rate") is not None and cand.get("error_rate") is not None:
            rate_delta = round(cand["error_rate"] - base["error_rate"], 6)
            limit = budgets.q8_max_cer_delta_abs if is_char else budgets.q8_max_wer_delta_abs
            if rate_delta > limit:
                hard_failures.append(
                    f"qa/{clip_id}: {'CER' if is_char else 'WER'} regressed "
                    f"+{rate_delta:.4f} (base={base['error_rate']:.4f}, cand={cand['error_rate']:.4f})"
                )
        if cand["norm_text"] != base["norm_text"] and not budgets.allow_q8_bounded:
            hard_failures.append(f"qa/{clip_id}: normalized transcript diverged")
        qa_comparisons[clip_id] = {
            "base_error_rate": base.get("error_rate"),
            "cand_error_rate": cand.get("error_rate"),
            "delta_error_rate": rate_delta,
            "raw_identical": base.get("text") == cand.get("text"),
            "norm_identical": base.get("norm_text") == cand.get("norm_text"),
        }
    if qa_comparisons:
        comparisons["qa"] = qa_comparisons

    # 5. Classify continuous breaches against exact same-cell (topology/budget/lane/metric) A/A noise.
    # Hard failures are never softened. Breaches inside exact-cell empirical A/A noise become
    # INCONCLUSIVE_WITHIN_AA_NOISE (never silently promoted to PASS).
    aa_by_scope: dict[str, dict[str, float]] = (
        aa_noise.get("by_scope") if isinstance(aa_noise, dict) else None
    ) or {}
    mult = budgets.aa_noise_multiplier
    applied_bounds: dict[str, dict[str, float]] = {}

    failures = list(hard_failures)
    inconclusive: list[dict[str, Any]] = []
    for breach in continuous_breaches:
        scope = breach["scope"]
        metric = breach["metric"]
        raw_val = aa_by_scope.get(scope, {}).get(metric)
        bound = round(float(raw_val) * mult, 3) if isinstance(raw_val, (int, float)) else None
        if bound is not None:
            applied_bounds.setdefault(scope, {})[metric] = bound
        if bound is not None and breach["observed"] <= bound:
            inconclusive.append(
                {
                    **breach,
                    "aa_noise_bound": bound,
                }
            )
        else:
            failures.append(breach["message"])

    if failures:
        verdict = "FAIL"
        passed = False
        stop_decision = "FAIL_FIX_OR_REJECT"
    elif inconclusive:
        verdict = "INCONCLUSIVE_WITHIN_AA_NOISE"
        passed = False
        stop_decision = "STOP_DO_NOT_EXPAND_WITHOUT_NEW_HYPOTHESIS"
    else:
        verdict = "PASS"
        passed = True
        stop_decision = "PASS"

    return {
        "passed": passed,
        "verdict": verdict,
        "stop_decision": stop_decision,
        "failures": failures,
        "inconclusive_within_aa_noise": inconclusive,
        "warnings": warnings,
        "aa_noise": aa_noise,
        "aa_noise_bounds": applied_bounds or None,
        "stop_policy": stop_policy,
        "comparisons": comparisons,
    }


def _parse_int_csv(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _run_gate_measurements(
    args: argparse.Namespace,
    *,
    probe_by_arm: dict[str, str],
    arms: list[str],
    topologies: list[tuple[str, str | None]],
    budgets: list[int],
    control_modes: list[str],
    cancel_ms: list[int],
    conc_budgets: list[int],
    conc_wavs: list[Path],
    rss_wavs: list[Path],
    groups: int,
    is_ship: bool,
    include_rss_split: bool,
    run_peer: bool,
    run_qa: bool,
) -> dict[str, Any]:
    cand_sha = _sha256_file(probe_by_arm["candidate"])
    base_sha = _sha256_file(probe_by_arm["baseline"]) if "baseline" in probe_by_arm else None
    report: dict[str, Any] = {
        "schema": "openasr.modelbench.perf_gate.v1",
        "gate_mode": args.gate_mode,
        "mode": "compare" if "baseline" in probe_by_arm else "baseline_only",
        "host_os": platform.system().lower(),
        "probes": {
            "baseline_sha256": base_sha,
            "candidate_sha256": cand_sha,
            "is_aa": bool(base_sha is not None and base_sha == cand_sha),
        },
        "model": args.model,
        "pack": str(args.pack.resolve()),
        "wav": str(args.wav.resolve()),
        "backend": args.backend,
        "groups": groups,
        "concurrent_cycles": args.concurrent_cycles,
        "concurrent_wavs": [str(w) for w in conc_wavs],
        "concurrent_budgets": list(conc_budgets),
        "retest_hypothesis": args.retest_hypothesis,
        "serial": {},
        "rss_cold": {},
        "rss_warm": {},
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
                group_arms = list(arms) + (["peer"] if (run_peer and args.peer_cmd) else [])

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

    # 1b. Built-in independent cold peak & post-warmup reset warm peak RSS split.
    if include_rss_split:
        stem_counts: dict[str, int] = {}
        for wp in rss_wavs:
            stem_counts[wp.stem] = stem_counts.get(wp.stem, 0) + 1
        used_labels: set[str] = set()
        labeled_rss_wavs: list[tuple[str, Path]] = []
        for idx, wp in enumerate(rss_wavs):
            label = wp.stem if stem_counts[wp.stem] == 1 else f"{wp.parent.name}/{wp.stem}"
            if label in used_labels:
                label = f"{label}#{idx}"
            used_labels.add(label)
            labeled_rss_wavs.append((label, wp))

        cell_idx = 0
        warm_runs = max(2, args.runs)
        for topo_name, cpuset in topologies:
            for budget in budgets:
                for wav_label, wav_path in labeled_rss_wavs:
                    split_key = f"{topo_name}|t={budget}|{wav_label}"
                    cold_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
                    warm_records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
                    for arm in interleave_order(cell_idx, arms):
                        cold_records[arm].append(
                            run_probe_process(
                                probe_by_arm[arm],
                                model=args.model,
                                pack=str(args.pack.resolve()),
                                wavs=[str(wav_path)],
                                mode="serial",
                                threads=budget,
                                backend=args.backend,
                                controlled=True,
                                language=args.language,
                                warmup=0,
                                runs=1,
                                cancel_ms=[],
                                concurrent_budgets=conc_budgets,
                                concurrent_cycles=1,
                                cpuset=cpuset,
                                timeout_s=args.timeout,
                                allow_env_thread_override=args.allow_env_thread_override,
                                reset_hwm_after_warmup=False,
                            )
                        )
                    for arm in interleave_order(cell_idx + 1, arms):
                        warm_records[arm].append(
                            run_probe_process(
                                probe_by_arm[arm],
                                model=args.model,
                                pack=str(args.pack.resolve()),
                                wavs=[str(wav_path)],
                                mode="serial",
                                threads=budget,
                                backend=args.backend,
                                controlled=True,
                                language=args.language,
                                warmup=max(1, args.warmup),
                                runs=warm_runs,
                                cancel_ms=[],
                                concurrent_budgets=conc_budgets,
                                concurrent_cycles=1,
                                cpuset=cpuset,
                                timeout_s=args.timeout,
                                allow_env_thread_override=args.allow_env_thread_override,
                                reset_hwm_after_warmup=True,
                            )
                        )
                    report["rss_cold"][split_key] = {
                        "topology": topo_name,
                        "budget": budget,
                        "wav": str(wav_path),
                        **{arm: summarize_rss_split_records(cold_records[arm], warm_reset=False) for arm in arms},
                    }
                    report["rss_warm"][split_key] = {
                        "topology": topo_name,
                        "budget": budget,
                        "wav": str(wav_path),
                        **{arm: summarize_rss_split_records(warm_records[arm], warm_reset=True) for arm in arms},
                    }
                    cell_idx += 1

    # 2. Serial timed cancellation + recovery.
    if cancel_ms and not args.skip_cancel:
        cancel_topos = topologies if is_ship else topologies[:1]
        cancel_budgets = budgets if is_ship else budgets[:1]
        cancel_groups = 1 if groups == 1 else (2 if is_ship else 1)
        for topo_name, cpuset in cancel_topos:
            for budget in cancel_budgets:
                key = f"{topo_name}|t={budget}"
                arm_records = {a: [] for a in arms}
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
        conc_groups = 1 if groups == 1 else (2 if is_ship else 1)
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
    if run_qa and args.qa_manifest:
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

    return report


def execute_scope(args: argparse.Namespace) -> dict[str, Any]:
    repo = args.repo.resolve() if args.repo else None
    if args.changed_file:
        changed_files = list(args.changed_file)
    else:
        if repo is None:
            raise ValueError("--repo is required when --changed-file is not provided")
        changed_files = perf_gate_scope.git_changed_files(
            repo, args.base, include_worktree=not args.no_worktree
        )
    return perf_gate_scope.build_verification_contract(
        changed_files,
        repo=repo,
        base_ref=args.base if not args.changed_file else None,
        explicit_target_models=args.target_model or [],
    )


def host_environment() -> dict[str, str | None]:
    def probe(read):
        try:
            return " ".join((read() or "").split()) or None
        except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
            return None

    return {
        "os_pretty_name": probe(lambda: platform.freedesktop_os_release().get("PRETTY_NAME")),
        "kernel": probe(platform.release),
        "glibc": probe(lambda: os.confstr("CS_GNU_LIBC_VERSION")),
        "gcc": probe(lambda: subprocess.check_output(["gcc", "--version"], encoding="utf-8", errors="replace",
                                                     stderr=subprocess.DEVNULL, timeout=2).partition("\n")[0]),
    }


def execute_gate(args: argparse.Namespace) -> dict[str, Any]:
    if args.gate_mode == "scope":
        return execute_scope(args)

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
    rss_wavs = [p.resolve() for p in (args.rss_wav or [args.wav])]
    if not args.skip_concurrent and cancel_ms and args.concurrent_cycles < 2:
        raise ValueError("--concurrent-cycles must be >= 2 when concurrent cancellation is enabled")
    if args.rss_split and args.skip_rss_split:
        raise ValueError("pass at most one of --rss-split or --skip-rss-split")
    if args.aa_calibrate and args.aa_report:
        raise ValueError("pass at most one of --aa-calibrate or --aa-report")
    if args.aa_calibrate and not args.baseline_probe:
        raise ValueError("--aa-calibrate requires --baseline-probe")
    if args.aa_noise_multiplier < 1.0:
        raise ValueError("--aa-noise-multiplier must be >= 1.0")

    include_rss_split = (is_ship and not args.skip_rss_split) or bool(args.rss_split)

    arms = ["baseline", "candidate"] if args.baseline_probe else ["candidate"]
    probe_by_arm = {"candidate": str(args.probe.resolve())}
    if args.baseline_probe:
        probe_by_arm["baseline"] = str(args.baseline_probe.resolve())

    aa_noise: dict[str, Any] | None = None
    aa_calibration_report: dict[str, Any] | None = None
    expected_base_sha = _sha256_file(probe_by_arm["baseline"]) if "baseline" in probe_by_arm else None
    expected_pack_name = args.pack.resolve().name
    expected_wav_name = args.wav.resolve().name
    expected_conc_wav_names = [w.name for w in conc_wavs] if not args.skip_concurrent else None
    expected_conc_budgets = list(conc_budgets) if not args.skip_concurrent else None
    if args.aa_report:
        loaded_aa = json.loads(Path(args.aa_report).read_text(encoding="utf-8"))
        aa_noise = extract_aa_noise_envelope(
            loaded_aa,
            expected_model=args.model,
            expected_backend=args.backend,
            expected_pack_name=expected_pack_name,
            expected_wav_name=expected_wav_name,
            expected_baseline_sha256=expected_base_sha,
            expected_concurrent_wav_names=expected_conc_wav_names,
            expected_concurrent_budgets=expected_conc_budgets,
        )
    elif args.aa_calibrate:
        base_bin = probe_by_arm["baseline"]
        aa_calibration_report = _run_gate_measurements(
            args,
            probe_by_arm={"baseline": base_bin, "candidate": base_bin},
            arms=["baseline", "candidate"],
            topologies=topologies,
            budgets=budgets,
            control_modes=control_modes,
            cancel_ms=cancel_ms,
            conc_budgets=conc_budgets,
            conc_wavs=conc_wavs,
            rss_wavs=rss_wavs,
            groups=1,
            is_ship=is_ship,
            include_rss_split=include_rss_split,
            run_peer=False,
            run_qa=False,
        )
        aa_noise = extract_aa_noise_envelope(
            aa_calibration_report,
            expected_model=args.model,
            expected_backend=args.backend,
            expected_pack_name=expected_pack_name,
            expected_wav_name=expected_wav_name,
            expected_baseline_sha256=expected_base_sha,
            expected_concurrent_wav_names=expected_conc_wav_names,
            expected_concurrent_budgets=expected_conc_budgets,
        )

    report = _run_gate_measurements(
        args,
        probe_by_arm=probe_by_arm,
        arms=arms,
        topologies=topologies,
        budgets=budgets,
        control_modes=control_modes,
        cancel_ms=cancel_ms,
        conc_budgets=conc_budgets,
        conc_wavs=conc_wavs,
        rss_wavs=rss_wavs,
        groups=groups,
        is_ship=is_ship,
        include_rss_split=include_rss_split,
        run_peer=True,
        run_qa=True,
    )
    if aa_calibration_report is not None:
        report["aa_calibration"] = {
            "envelope": aa_noise,
            "serial": aa_calibration_report["serial"],
            "rss_cold": aa_calibration_report["rss_cold"],
            "rss_warm": aa_calibration_report["rss_warm"],
            "cancel": aa_calibration_report["cancel"],
            "concurrent": aa_calibration_report["concurrent"],
        }

    gate_budgets = GateBudgets(
        serial_cancel_abs_ms=args.serial_cancel_abs_ms,
        serial_cancel_delta_ms=args.serial_cancel_delta_ms,
        conc_cancel_abs_ms=args.conc_cancel_abs_ms,
        conc_cancel_delta_ms=args.conc_cancel_delta_ms,
        conc_normal_max_reg_pct=args.conc_normal_max_reg_pct,
        conc_lane_max_reg_pct=args.conc_lane_max_reg_pct,
        conc_lane_tail_max_reg_pct=args.conc_lane_tail_max_reg_pct,
        conc_lane_tail_min_delta_ms=args.conc_lane_tail_min_delta_ms,
        mem_tradeoff_min_speedup_pct=args.mem_tradeoff_min_speedup_pct,
        mem_tradeoff_abs_mib=args.mem_tradeoff_abs_mib,
        mem_tradeoff_rel_pct=args.mem_tradeoff_rel_pct,
        mem_strict_abs_mib=args.mem_strict_abs_mib,
        allow_q8_bounded=args.allow_q8_bounded,
        q8_max_wer_delta_abs=args.q8_max_wer_delta_abs,
        q8_max_cer_delta_abs=args.q8_max_cer_delta_abs,
        aa_noise_multiplier=args.aa_noise_multiplier,
        protection_mode=args.protection_mode,
        protection_serial_max_reg_pct=args.protection_serial_max_reg_pct,
    )
    report["gate"] = evaluate_gate(report, gate_budgets, aa_noise=aa_noise)
    report["host_env"] = host_environment()
    return report


def format_summary(report: dict[str, Any]) -> str:
    if report.get("schema") == perf_gate_scope.SCHEMA_VERSION:
        return perf_gate_scope.format_scope_summary(report)
    gate = report["gate"]
    lines = [
        f"perf-gate ({report['gate_mode']} / {report['mode']}) model={report['model']} verdict={gate['verdict']}"
    ]
    if "host_env" in report:
        lines.append("  [host_env] " + "; ".join(f"{k}={v or 'unknown'}" for k, v in report["host_env"].items()))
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

    for sec, label in (("rss_cold", "rss-cold"), ("rss_warm", "rss-warm")):
        for key, cell in report.get(sec, {}).items():
            cand = cell["candidate"]
            parts = []
            if "baseline" in cell and key in gate["comparisons"].get(sec, {}):
                c = gate["comparisons"][sec][key]
                parts.append(f"base={c['base_peak_mib']}MiB")
                parts.append(f"cand={c['cand_peak_mib']}MiB")
                if c.get("mem_delta_mib") is not None:
                    parts.append(f"delta={c['mem_delta_mib']:+.2f}MiB")
                if sec == "rss_warm":
                    parts.append(f"reset_verified={c.get('hwm_reset_verified')}")
            elif cand.get("peak_mib") is not None:
                parts.append(f"cand={cand['peak_mib']:.1f}MiB")
                if sec == "rss_warm":
                    parts.append(f"reset_verified={cand.get('hwm_reset_verified')}")
            lines.append(f"  [{label}] {key}: " + ", ".join(parts))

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
            if "normal_wave_makespan_delta_pct" in c:
                extra += f" normal_mk_delta={c['normal_wave_makespan_delta_pct']:+.2f}%"
            if "normal_latency_delta_pct" in c:
                extra += f" normal_delta={c['normal_latency_delta_pct']:+.2f}%"
            if "cancel_wave_makespan_delta_pct" in c:
                extra += f" cancel_mk_delta={c['cancel_wave_makespan_delta_pct']:+.2f}%"
            if "sibling_latency_delta_pct" in c:
                extra += f" sibling_delta={c['sibling_latency_delta_pct']:+.2f}%"
        lines.append(
            f"  [concurrent] {key}: cancel_med={cand['cancel_median_ms']}ms "
            f"normal_mk={cand.get('normal_wave_makespan_median_ms')}ms "
            f"normal_med={cand['normal_median_ms']}ms "
            f"cancel_mk={cand.get('cancel_wave_makespan_median_ms')}ms "
            f"sib_med={cand.get('sibling_median_ms')}ms "
            f"mismatches={len(cand['isolation_mismatches'])}{extra}"
        )

    if gate.get("aa_noise"):
        scopes = (gate["aa_noise"].get("by_scope") or {})
        lines.append(f"  [aa-noise] calibrated_scopes={len(scopes)}")
    if gate["failures"]:
        lines.append("  FAILURES:")
        for item in gate["failures"]:
            lines.append(f"    - {item}")
    if gate.get("inconclusive_within_aa_noise"):
        lines.append(f"  INCONCLUSIVE_WITHIN_AA_NOISE (stop_decision={gate.get('stop_decision')}):")
        for item in gate["inconclusive_within_aa_noise"]:
            lines.append(
                f"    - {item['message']} [aa_bound={item['aa_noise_bound']}]"
            )
    if gate["warnings"]:
        lines.append("  WARNINGS:")
        for item in gate["warnings"]:
            lines.append(f"    - {item}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="gate_mode", required=True)

    sp = sub.add_parser(
        "scope",
        help="compute dependency-aware verification contract shared by primary agent and reviewer",
    )
    sp.add_argument("--repo", type=Path, default=Path("."), help="git repository checkout root")
    sp.add_argument("--base", default="origin/main", help="git base ref for diff inspection")
    sp.add_argument("--no-worktree", action="store_true", help="inspect committed base..HEAD diff only")
    sp.add_argument(
        "--changed-file",
        action="append",
        help="explicit relative changed path (repeatable; skips git diff when provided)",
    )
    sp.add_argument(
        "--target-model",
        action="append",
        help="explicit target model id already covered by target ship gate (repeatable)",
    )
    sp.add_argument("--out", type=Path, help="write JSON verification contract to path")
    sp.add_argument("--json", action="store_true", help="print JSON verification contract to stdout")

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
        p.add_argument(
            "--rss-wav",
            action="append",
            type=Path,
            help="WAV paths for independent cold & post-warmup reset warm RSS split (repeatable; defaults to --wav)",
        )
        p.add_argument(
            "--rss-split",
            action="store_true",
            help="enable independent cold-peak and post-warmup reset warm-peak RSS checks (default on in ship)",
        )
        p.add_argument(
            "--skip-rss-split",
            action="store_true",
            help="skip independent cold/warm RSS split in ship mode",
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
        p.add_argument(
            "--aa-calibrate",
            action="store_true",
            help="run a 1-group baseline-vs-baseline A/A calibration pass to bound empirical host noise",
        )
        p.add_argument(
            "--aa-report",
            type=Path,
            help="reuse an existing same-host A/A perf-gate compare JSON report for empirical noise bounds",
        )
        p.add_argument(
            "--aa-noise-multiplier",
            type=float,
            default=1.15,
            help="multiplier applied to observed same-scenario A/A noise floor (default 1.15)",
        )
        p.add_argument(
            "--protection-mode",
            action="store_true",
            help="mark run as a zero-speedup cross-model regression protection check",
        )
        p.add_argument(
            "--protection-serial-max-reg-pct",
            type=float,
            default=3.0,
            help="max allowed serial latency regression %% under --protection-mode (default 3.0)",
        )
        p.add_argument(
            "--retest-hypothesis",
            help="explicit new diagnostic hypothesis justifying a retest or >48 concurrent cycles",
        )
        p.add_argument("--out", type=Path, help="write full JSON report to path")
        p.add_argument("--json", action="store_true", help="print full JSON report to stdout")
        # Product engineering boundary overrides (defaults match approved blueprint).
        p.add_argument("--serial-cancel-abs-ms", type=float, default=30.0)
        p.add_argument("--serial-cancel-delta-ms", type=float, default=5.0)
        p.add_argument("--conc-cancel-abs-ms", type=float, default=50.0)
        p.add_argument("--conc-cancel-delta-ms", type=float, default=10.0)
        p.add_argument("--conc-normal-max-reg-pct", type=float, default=10.0)
        p.add_argument("--conc-lane-max-reg-pct", type=float, default=100.0)
        p.add_argument("--conc-lane-tail-max-reg-pct", type=float, default=200.0)
        p.add_argument("--conc-lane-tail-min-delta-ms", type=float, default=1000.0)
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
        return EXIT_ERROR
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_summary(report))
    if report.get("schema") == perf_gate_scope.SCHEMA_VERSION:
        return EXIT_PASS
    verdict = report["gate"]["verdict"]
    if verdict in ("PASS", "BASELINE_OK"):
        return EXIT_PASS
    if verdict == "INCONCLUSIVE_WITHIN_AA_NOISE":
        return EXIT_INCONCLUSIVE
    return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
