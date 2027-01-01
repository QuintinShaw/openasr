import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench
import perf_gate


FAKE_PROBE_SCRIPT = """#!/usr/bin/env python3
import hashlib, json, os, sys

cfg = json.loads(os.environ[sys.argv[1]])
if cfg.get("check_clean_env"):
    for name in ("OPENASR_DIAGNOSTICS", "OPENASR_TIMING", "OPENASR_QWEN_ENCODER_PROFILE"):
        assert name not in os.environ, name
    assert os.environ.get("PROBE_ENV_SENTINEL") == "preserved"
args = sys.argv[2:]
mode = "serial"
threads = 0
wavs = []
runs = 3
warmup = 1
reset_hwm = False
cancel_ms = []
conc_budgets = [8, 2, 0, 4]
conc_cycles = 2
controlled = True
i = 0
while i < len(args):
    a = args[i]
    if a == "--mode":
        mode = args[i + 1]; i += 2
    elif a == "--threads":
        threads = int(args[i + 1]); i += 2
    elif a == "--wav":
        wavs.append(args[i + 1]); i += 2
    elif a == "--runs":
        runs = int(args[i + 1]); i += 2
    elif a == "--warmup":
        warmup = int(args[i + 1]); i += 2
    elif a == "--reset-hwm-after-warmup":
        reset_hwm = True; i += 1
    elif a == "--cancel-ms":
        cancel_ms = [int(x) for x in args[i + 1].split(",") if x]; i += 2
    elif a == "--concurrent-budgets":
        conc_budgets = [int(x) for x in args[i + 1].split(",") if x]; i += 2
    elif a == "--concurrent-cycles":
        conc_cycles = int(args[i + 1]); i += 2
    elif a == "--plain":
        controlled = False; i += 1
    elif a in ("--model", "--pack", "--backend", "--language"):
        i += 2
    else:
        i += 1

if cfg.get("record_order_file"):
    with open(cfg["record_order_file"], "a", encoding="utf-8") as fh:
        fh.write(cfg["tag"] + "\\n")

print(json.dumps({"event": "service", "service_ms": 12.0, "controlled": controlled}))

def emit_run(**kw):
    txt = kw.get("text", "")
    if "text" in kw:
        kw["text_sha256"] = hashlib.sha256(txt.encode()).hexdigest()
    print(json.dumps({"event": "run", **kw}))

if mode == "serial":
    is_cold_only = (warmup == 0 and runs == 1)
    warmup_peak = cfg.get("warmup_peak_mib", cfg["peak_mib"])
    cold_peak = cfg.get("cold_peak_mib", cfg["peak_mib"])
    warm_peak = cfg.get("warm_peak_mib", cfg["peak_mib"]) if reset_hwm else cfg["peak_mib"]
    if is_cold_only:
        warm_peak = cold_peak
    for w in range(warmup):
        emit_run(run=w, lane=0, cycle=0, phase="warmup", engine_ms=cfg["cold_ms"],
                 budget=threads, controlled=controlled, canceled=False,
                 hwm_kib=int(warmup_peak * 1024), truncated=cfg.get("truncated", 0),
                 text=cfg["text"])
    if reset_hwm and warmup > 0 and not cfg.get("omit_hwm_reset", False):
        supported = cfg.get("hwm_reset_supported", True)
        verified = cfg.get("hwm_reset_verified", supported)
        print(json.dumps({
            "event": "hwm_reset",
            "supported": supported,
            "verified": verified,
            "pre_reset_hwm_kib": int(warmup_peak * 1024),
            "post_reset_hwm_kib": int(warm_peak * 1024),
            "post_reset_rss_kib": int(warm_peak * 1024),
        }))
        if cfg.get("hwm_reset_exit_fail", False):
            sys.exit(1)
    for r in range(runs):
        txt = cfg["flaky_text"] if (cfg.get("flaky_text") and r == runs - 1) else cfg["text"]
        emit_run(run=warmup + r, lane=0, cycle=r + 1, phase="warm", engine_ms=cfg["warm_ms"],
                 budget=threads, controlled=controlled, canceled=False,
                 hwm_kib=int(warm_peak * 1024), truncated=cfg.get("truncated", 0),
                 non_caller_voluntary_switches=cfg.get("switches", 10),
                 text=txt)
elif mode == "cancel":
    for idx, delay in enumerate(cancel_ms):
        failed = bool(cfg.get("cancel_fail", False))
        emit_run(run=idx * 2, lane=0, cycle=idx + 1, phase="cancel", engine_ms=delay + cfg["cancel_ms"],
                 budget=threads, controlled=True, canceled=not failed,
                 cancel_latency_ms=cfg["cancel_ms"], hwm_kib=int(cfg["peak_mib"] * 1024))
        if failed:
            sys.exit(1)
        emit_run(run=idx * 2 + 1, lane=0, cycle=idx + 1, phase="recovery", engine_ms=cfg["warm_ms"],
                 budget=threads, controlled=True, canceled=False,
                 hwm_kib=int(cfg["peak_mib"] * 1024), truncated=cfg.get("truncated", 0),
                 text=cfg["text"])
elif mode == "concurrent":
    for lane, b in enumerate(conc_budgets):
        emit_run(run=lane, lane=lane, cycle=0, phase="serial_ref", engine_ms=cfg["warm_ms"],
                 budget=b, controlled=True, canceled=False, hwm_kib=int(cfg["peak_mib"] * 1024),
                 truncated=cfg.get("truncated", 0), text=f"lane-{lane}")
    for cycle in range(1, conc_cycles + 1):
        do_cancel = bool(cancel_ms) and (cycle % 2 == 1)
        for lane, b in enumerate(conc_budgets):
            if lane == 0 and do_cancel:
                emit_run(run=cycle * 4 + lane, lane=lane, cycle=cycle, phase="concurrent_cancel",
                         engine_ms=130.0 + cfg["conc_cancel_ms"], budget=b, controlled=True,
                         canceled=True, cancel_latency_ms=cfg["conc_cancel_ms"],
                         hwm_kib=int(cfg["peak_mib"] * 1024))
            else:
                phase = "concurrent_sibling" if do_cancel else "concurrent_normal"
                txt = "CORRUPTED" if (cfg.get("corrupt_iso") and lane == 1) else f"lane-{lane}"
                cycle_map = cfg.get("cycle_lane_ms", {}).get(str(cycle), {})
                if str(lane) in cycle_map:
                    lane_ms = cycle_map[str(lane)]
                elif do_cancel:
                    lane_ms = cfg.get("lane_sibling_ms", {}).get(
                        str(lane),
                        cfg.get("lane_normal_ms", {}).get(str(lane), cfg["conc_normal_ms"]),
                    )
                else:
                    lane_ms = cfg.get("lane_normal_ms", {}).get(str(lane), cfg["conc_normal_ms"])
                emit_run(run=cycle * 4 + lane, lane=lane, cycle=cycle, phase=phase,
                         engine_ms=lane_ms, budget=b, controlled=True,
                         canceled=False, hwm_kib=int(cfg["peak_mib"] * 1024),
                         truncated=cfg.get("truncated", 0), text=txt)
    emit_run(run=99, lane=0, cycle=conc_cycles + 1, phase="recovery", engine_ms=cfg["warm_ms"],
             budget=conc_budgets[0], controlled=True, canceled=False,
             hwm_kib=int(cfg["peak_mib"] * 1024), truncated=cfg.get("truncated", 0), text="lane-0")
"""


class PerfGateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.driver = self.root / "fake_probe.py"
        self.driver.write_text(FAKE_PROBE_SCRIPT, encoding="utf-8")
        self.driver.chmod(self.driver.stat().st_mode | stat.S_IEXEC)
        self.pack = self.root / "model.oasr"
        self.pack.write_bytes(b"pack")
        self.wav = self.root / "clip.wav"
        self.wav.write_bytes(b"wav")

    def make_wrapper(self, name: str, env_var: str) -> Path:
        if os.name == "nt":
            wrapper = self.root / f"{name}.cmd"
            wrapper.write_text(
                f'@echo off\r\n"{sys.executable}" "{self.driver}" {env_var} %*\r\n',
                encoding="utf-8",
            )
            return wrapper
        wrapper = self.root / f"{name}.sh"
        wrapper.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{self.driver}" "{env_var}" "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
        return wrapper

    def run_cli(self, argv: list[str], extra_env: dict[str, str]) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.pop(perf_gate.THREAD_ENV_VAR, None)
        env.update(extra_env)
        return subprocess.run(
            [sys.executable, str(Path(bench.__file__)), "perf-gate", *argv],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_probe_clears_inherited_new_and_legacy_diagnostics(self):
        probe = self.make_wrapper("clean-env", "FAKE_CLEAN_CFG")
        cfg = {"check_clean_env": True, "peak_mib": 10, "cold_ms": 2,
               "warm_ms": 1, "text": "synthetic"}
        inherited = {"FAKE_CLEAN_CFG": json.dumps(cfg), "PROBE_ENV_SENTINEL": "preserved",
                     "OPENASR_DIAGNOSTICS": "timing,tokens,tensors,graph",
                     "OPENASR_TIMING": "1", "OPENASR_QWEN_ENCODER_PROFILE": "1"}
        with patch.dict(os.environ, inherited):
            with patch.dict(os.environ, {perf_gate.THREAD_ENV_VAR: ""}):
                os.environ.pop(perf_gate.THREAD_ENV_VAR)
                result = perf_gate.run_probe_process(
                    str(probe), model="test", pack=str(self.pack), wavs=[str(self.wav)],
                    mode="serial", threads=1, backend="cpu", controlled=True, language=None,
                    warmup=0, runs=1, cancel_ms=[], concurrent_budgets=[], concurrent_cycles=0,
                    cpuset=None, timeout_s=10, allow_env_thread_override=False)
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(len(result["runs"]), 1)

    def test_fast_gate_pass_with_memory_tradeoff_and_ab_ba_ab_order(self):
        order_file = self.root / "order.txt"
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "record_order_file": str(order_file),
            "cold_ms": 5000.0,
            "warm_ms": 4000.0,
            "peak_mib": 1000.0,
            "cancel_ms": 15.0,
            "conc_cancel_ms": 20.0,
            "conc_normal_ms": 4200.0,
            "switches": 500000,
            "text": "Hello world.",
        }
        # 20% faster, +22 MiB peak RSS (allowed because speedup >= 10% and +22 <= 30 MiB),
        # serial cancel 21ms (+6ms delta, allowed because abs <= 30ms),
        # conc cancel 28ms (+8ms delta, allowed because abs <= 50ms and delta <= 10ms),
        # conc normal latency improved.
        cand_cfg = {
            "tag": "cand",
            "record_order_file": str(order_file),
            "cold_ms": 3900.0,
            "warm_ms": 3200.0,
            "peak_mib": 1022.0,
            "cancel_ms": 21.0,
            "conc_cancel_ms": 28.0,
            "conc_normal_ms": 3500.0,
            "switches": 4,
            "text": "hello world",
        }
        out_json = self.root / "report.json"
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--groups",
                "3",
                "--topologies",
                "unpinned",
                "--budgets",
                "0",
                "--out",
                str(out_json),
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_cfg),
            },
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(report["gate"]["verdict"], "PASS")
        self.assertAlmostEqual(
            report["gate"]["comparisons"]["serial"]["unpinned|t=0|controlled"]["speedup_pct"],
            20.0,
            places=1,
        )
        # First 6 lines come from the 3 serial groups: AB, BA, AB.
        serial_order = order_file.read_text(encoding="utf-8").splitlines()[:6]
        self.assertEqual(serial_order, ["base", "cand", "cand", "base", "base", "cand"])

    def test_gate_rejects_concurrent_cancel_and_normal_latency_regression(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "cold_ms": 5000.0,
            "warm_ms": 4000.0,
            "peak_mib": 1000.0,
            "cancel_ms": 15.0,
            "conc_cancel_ms": 11.3,
            "conc_normal_ms": 4000.0,
            "text": "hello world",
        }
        cand_cfg = {
            "tag": "cand",
            "cold_ms": 4000.0,
            "warm_ms": 3200.0,
            "peak_mib": 1000.0,
            "cancel_ms": 14.0,
            "conc_cancel_ms": 25.3,  # +14ms > 10ms budget -> FAIL
            "conc_normal_ms": 4600.0,  # +15% > 10% budget -> FAIL
            "text": "hello world",
        }
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "firered-aed",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_cfg),
            },
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        report = json.loads(res.stdout)
        self.assertEqual(report["gate"]["verdict"], "FAIL")
        joined = "\n".join(report["gate"]["failures"])
        self.assertIn("cancel median 25.30ms", joined)
        self.assertIn("normal-wave makespan regressed +15.00%", joined)
        self.assertIn("normal-wave aggregate median regressed +15.00%", joined)
        self.assertIn("cancel-wave makespan regressed +15.00%", joined)
        self.assertIn("cancel-wave aggregate sibling median regressed +15.00%", joined)

    def test_gate_rejects_env_thread_override_by_default(self):
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        cand_cfg = {
            "tag": "cand",
            "cold_ms": 5000.0,
            "warm_ms": 4000.0,
            "peak_mib": 1000.0,
            "cancel_ms": 10.0,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 4000.0,
            "text": "hello",
        }
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
            ],
            {
                "FAKE_CAND_CFG": json.dumps(cand_cfg),
                perf_gate.THREAD_ENV_VAR: "8",
            },
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn(perf_gate.THREAD_ENV_VAR, res.stderr)

    def test_gate_rejects_isolation_mismatch_and_truncation_increase(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "cold_ms": 5000.0,
            "warm_ms": 4000.0,
            "peak_mib": 1000.0,
            "cancel_ms": 10.0,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 4000.0,
            "truncated": 0,
            "text": "hello",
        }
        cand_cfg = {
            "tag": "cand",
            "cold_ms": 4000.0,
            "warm_ms": 3200.0,
            "peak_mib": 1000.0,
            "cancel_ms": 10.0,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 3800.0,
            "truncated": 1,
            "corrupt_iso": True,
            "text": "hello",
        }
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_cfg),
            },
        )
        self.assertEqual(res.returncode, 1)
        report = json.loads(res.stdout)
        joined = "\n".join(report["gate"]["failures"])
        self.assertIn("truncation increased", joined)
        self.assertIn("isolation mismatch", joined)

    def test_baseline_only_with_peer_comparison_and_qa_wer(self):
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        peer_script = self.root / "peer.py"
        peer_script.write_text(
            "import json; print(json.dumps({'engine_ms': 2500.0, 'text': 'hello world'}))",
            encoding="utf-8",
        )
        qa_manifest = self.root / "qa.json"
        qa_manifest.write_text(
            json.dumps([{"id": "en-30s", "wav": str(self.wav), "ref": "hello world", "lang": "en"}]),
            encoding="utf-8",
        )
        cand_cfg = {
            "tag": "cand",
            "cold_ms": 5000.0,
            "warm_ms": 3750.0,
            "peak_mib": 1200.0,
            "cancel_ms": 12.0,
            "conc_cancel_ms": 18.0,
            "conc_normal_ms": 3900.0,
            "text": "hello world",
        }
        res = self.run_cli(
            [
                "ship",
                "--probe",
                str(cand_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--topologies",
                "unpinned",
                "--budgets",
                "0",
                "--groups",
                "2",
                "--peer-cmd",
                f'"{sys.executable}" "{peer_script}" --wav {{wav}} -t {{threads}}',
                "--qa-manifest",
                str(qa_manifest),
                "--json",
            ],
            {"FAKE_CAND_CFG": json.dumps(cand_cfg)},
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        report = json.loads(res.stdout)
        self.assertEqual(report["gate"]["verdict"], "BASELINE_OK")
        cell = report["serial"]["unpinned|t=0|controlled"]
        self.assertEqual(cell["peer"]["median_ms"], 2500.0)
        self.assertEqual(report["qa"]["en-30s"]["candidate"]["error_rate"], 0.0)

    def test_relative_dot_slash_probe_resolves_to_absolute_path(self):
        cand_bin = self.make_wrapper("relcand", "FAKE_CAND_CFG")
        cand_cfg = {
            "tag": "cand",
            "cold_ms": 500.0,
            "warm_ms": 400.0,
            "peak_mib": 100.0,
            "cancel_ms": 5.0,
            "conc_cancel_ms": 5.0,
            "conc_normal_ms": 420.0,
            "text": "ok",
        }
        env = dict(os.environ)
        env.pop(perf_gate.THREAD_ENV_VAR, None)
        env["FAKE_CAND_CFG"] = json.dumps(cand_cfg)
        res = subprocess.run(
            [
                sys.executable,
                str(Path(bench.__file__)),
                "perf-gate",
                "fast",
                "--probe",
                f"./{cand_bin.name}",
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                f"./{self.pack.name}",
                "--wav",
                f"./{self.wav.name}",
                "--skip-cancel",
                "--skip-concurrent",
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_gate_catches_flaky_serial_text_single_lane_starvation_and_cancel_exit(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "cold_ms": 5000.0,
            "warm_ms": 4000.0,
            "peak_mib": 1000.0,
            "cancel_ms": 10.0,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 1000.0,
            "lane_normal_ms": {"0": 1000.0, "1": 1000.0, "2": 1000.0, "3": 1000.0},
            "text": "hello world",
        }
        # Corrupts 1/3 warm runs, starves only lane 3 (+25% while lanes 0..2 stay flat), and fails cancel.
        cand_cfg = {
            "tag": "cand",
            "cold_ms": 4000.0,
            "warm_ms": 3500.0,
            "peak_mib": 1000.0,
            "cancel_ms": 10.0,
            "cancel_fail": True,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 1000.0,
            "lane_normal_ms": {"0": 950.0, "1": 950.0, "2": 950.0, "3": 1250.0},
            "text": "hello world",
            "flaky_text": "corrupted last run",
        }
        out_json = self.root / "fail_report.json"
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--out",
                str(out_json),
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_cfg),
            },
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        report = json.loads(out_json.read_text(encoding="utf-8"))
        joined = "\n".join(report["gate"]["failures"])
        self.assertIn("candidate transcript varied across repeats", joined)
        self.assertIn("cancel failure(s)", joined)
        self.assertIn("normal-wave makespan regressed +25.00%", joined)
        self.assertIn("cancel-wave makespan regressed +25.00%", joined)

    def test_cpuset_thread_resolution_and_concurrent_cycles_validation(self):
        self.assertEqual(perf_gate.resolve_peer_threads(0, "0-7"), 8)
        self.assertEqual(perf_gate.resolve_peer_threads(0, "0,2,4,6"), 4)
        self.assertEqual(perf_gate.resolve_peer_threads(4, "0-7"), 4)
        win_tokens = perf_gate.split_peer_cmd(
            '"C:\\Program Files\\Python\\python.exe" "C:\\tmp\\my peer.py" --wav "{wav}" --threads {threads}',
            posix=False,
        )
        self.assertEqual(
            win_tokens,
            [
                "C:\\Program Files\\Python\\python.exe",
                "C:\\tmp\\my peer.py",
                "--wav",
                "{wav}",
                "--threads",
                "{threads}",
            ],
        )
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--concurrent-cycles",
                "1",
            ],
            {"FAKE_CAND_CFG": json.dumps({"tag": "cand", "cold_ms": 1, "warm_ms": 1, "peak_mib": 1, "cancel_ms": 1, "conc_cancel_ms": 1, "conc_normal_ms": 1, "text": "x"})},
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("--concurrent-cycles must be >= 2", res.stderr)

    def test_scope_contract_skips_isolated_model_and_requires_shared_or_unknown(self):
        repo_root = Path(perf_gate.__file__).resolve().parents[2]
        # 1. Isolated single-family change (like Parakeet TDT executor + docs/ARCHITECTURE.md) -> SKIPPED.
        res = self.run_cli(
            [
                "scope",
                "--repo",
                str(repo_root),
                "--changed-file",
                "docs/ARCHITECTURE.md",
                "--changed-file",
                "crates/openasr-core/src/models/parakeet_tdt/executor.rs",
                "--json",
            ],
            {},
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        contract = json.loads(res.stdout)
        self.assertEqual(contract["schema"], "openasr.modelbench.verification_contract.v1")
        self.assertEqual(contract["dependency_graph_source"], "repo_scan")
        self.assertEqual(contract["target_models"], ["parakeet-tdt-0.6b-v3"])
        self.assertEqual(contract["cross_model_protection"]["status"], "SKIPPED")
        self.assertEqual(contract["cross_model_protection"]["models"], [])

        # 2. Shared session runtime change -> REQUIRED across active SessionPool peers.
        res2 = self.run_cli(
            [
                "scope",
                "--repo",
                str(repo_root),
                "--changed-file",
                "crates/openasr-core/src/models/native_execution_services/session.rs",
                "--json",
            ],
            {},
        )
        self.assertEqual(res2.returncode, 0, res2.stdout + res2.stderr)
        c2 = json.loads(res2.stdout)
        self.assertEqual(c2["cross_model_protection"]["status"], "REQUIRED")
        self.assertIn("qwen3-asr-0.6b", c2["cross_model_protection"]["models"])
        self.assertIn("funasr-nano", c2["cross_model_protection"]["models"])

        # 3. The shared causal decoder protects all five consumers, not just Qwen.
        res3 = self.run_cli(
            [
                "scope",
                "--repo",
                str(repo_root),
                "--changed-file",
                "crates/openasr-core/src/nn/causal_lm/compile.rs",
                "--json",
            ],
            {},
        )
        self.assertEqual(res3.returncode, 0, res3.stdout + res3.stderr)
        c3 = json.loads(res3.stdout)
        self.assertEqual(c3["cross_model_protection"]["status"], "REQUIRED")
        self.assertIn("funasr-nano", c3["cross_model_protection"]["models"])
        self.assertIn("firered-llm", c3["cross_model_protection"]["models"])
        self.assertIn("moss-transcribe-diarize", c3["cross_model_protection"]["models"])
        self.assertIn("mimo-asr", c3["cross_model_protection"]["models"])
        self.assertIn("qwen3-asr-0.6b", c3["cross_model_protection"]["models"])

        # The Qwen adapter itself no longer supplies the other families' decoder.
        isolated = self.run_cli(
            ["scope", "--repo", str(repo_root), "--changed-file",
             "crates/openasr-core/src/models/qwen/ggml_executor.rs", "--json"],
            {},
        )
        self.assertEqual(isolated.returncode, 0, isolated.stdout + isolated.stderr)
        adapter = json.loads(isolated.stdout)
        self.assertEqual(adapter["target_models"], ["qwen3-asr-0.6b"])
        self.assertEqual(adapter["cross_model_protection"]["status"], "SKIPPED")

        # 4. Only the shared frontend and BPE have cross-family consumers.
        res4 = self.run_cli(
            [
                "scope",
                "--repo",
                str(repo_root),
                "--changed-file",
                "crates/openasr-core/src/models/cohere/ggml_executor.rs",
                "--json",
            ],
            {},
        )
        self.assertEqual(res4.returncode, 0, res4.stdout + res4.stderr)
        c4 = json.loads(res4.stdout)
        self.assertEqual(c4["target_models"], ["cohere-transcribe-03-2026"])
        self.assertEqual(c4["cross_model_protection"]["status"], "SKIPPED")
        self.assertEqual(c4["cross_model_protection"]["models"], [])
        self.assertEqual(c4["cross_model_protection"]["unit_conformance_families"], [])

        cohere_models = ["cohere-transcribe-03-2026", "cohere-transcribe-nano"]
        for module in ("audio/nemo_filterbank.rs", "nn/cohere_bpe.rs"):
            with self.subTest(module=module):
                result = self.run_cli(
                    ["scope", "--repo", str(repo_root), "--changed-file",
                     f"crates/openasr-core/src/{module}", "--json"],
                    {},
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                protection = json.loads(result.stdout)["cross_model_protection"]
                self.assertEqual(protection["status"], "REQUIRED")
                if module.startswith("audio/"):
                    # Shared audio currently triggers the conservative global gate.
                    for model in ["moonshine-base", *cohere_models]:
                        self.assertIn(model, protection["models"])
                else:
                    self.assertEqual(protection["models"], cohere_models)

        # 5. Unknown core source file -> fail-closed REQUIRED.
        res5 = self.run_cli(
            [
                "scope",
                "--repo",
                str(repo_root),
                "--changed-file",
                "crates/openasr-core/src/new_shared_subsystem.rs",
                "--json",
            ],
            {},
        )
        self.assertEqual(res5.returncode, 0, res5.stdout + res5.stderr)
        c5 = json.loads(res5.stdout)
        self.assertEqual(c5["cross_model_protection"]["status"], "REQUIRED")

        # 6. Docs and modelbench tooling only -> SKIPPED.
        res6 = self.run_cli(
            [
                "scope",
                "--repo",
                str(repo_root),
                "--changed-file",
                "tooling/modelbench/perf_gate.py",
                "--changed-file",
                "crates/openasr-core/examples/perf_gate_probe.rs",
                "--json",
            ],
            {},
        )
        self.assertEqual(res6.returncode, 0, res6.stdout + res6.stderr)
        c6 = json.loads(res6.stdout)
        self.assertEqual(c6["cross_model_protection"]["status"], "SKIPPED")

    def test_builtin_rss_split_catches_cold_and_post_warmup_warm_regressions(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        # Both share identical warmup peak (2000 MiB) and regular serial peak (2000 MiB),
        # so without post-warmup HWM reset the +18 MiB warm-only regression would be masked!
        base_cfg = {
            "tag": "base",
            "cold_ms": 1000.0,
            "warm_ms": 1000.0,
            "peak_mib": 2000.0,
            "warmup_peak_mib": 2000.0,
            "cold_peak_mib": 1950.0,
            "warm_peak_mib": 1500.0,
            "cancel_ms": 10.0,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 1000.0,
            "text": "hello world",
        }
        cand_cfg = {
            **base_cfg,
            "tag": "cand",
            "cold_peak_mib": 1966.0,  # +16 MiB > +10 MiB strict budget
            "warm_peak_mib": 1518.0,  # +18 MiB > +10 MiB strict budget (masked without reset!)
        }
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--rss-split",
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_cfg),
            },
        )
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        report = json.loads(res.stdout)
        joined = "\n".join(report["gate"]["failures"])
        self.assertIn("memory/rss_cold:", joined)
        self.assertIn("memory/rss_warm:", joined)
        self.assertTrue(report["gate"]["comparisons"]["rss_warm"]["unpinned|t=0|clip"]["hwm_reset_verified"])

    def test_aa_noise_calibration_marks_inconclusive_without_softening_hard_failures(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_sha = perf_gate._sha256_file(str(base_bin))
        # Saved same-host A/A report showing +/-20 MiB per-cell RSS jitter and +/-18% lane 3 jitter.
        aa_report = {
            "mode": "compare",
            "model": "funasr-nano",
            "backend": "cpu",
            "pack": str(self.pack),
            "wav": str(self.wav),
            "concurrent_wavs": [str(self.wav)],
            "concurrent_budgets": [8, 2, 0, 4],
            "probes": {
                "baseline_sha256": base_sha,
                "candidate_sha256": base_sha,
                "is_aa": True,
            },
            "serial": {
                "unpinned|t=0|controlled": {
                    "baseline": {"warm_median_ms": 4000.0, "peak_mib": 2140.0},
                    "candidate": {"warm_median_ms": 4002.0, "peak_mib": 2160.0},
                }
            },
            "cancel": {
                "unpinned|t=0": {
                    "baseline": {"cancel_median_ms": 7.5, "peak_mib": 2140.0},
                    "candidate": {"cancel_median_ms": 8.0, "peak_mib": 2160.0},
                }
            },
            "concurrent": {
                "unpinned": {
                    "baseline": {
                        "peak_mib": 2530.0,
                        "cancel_median_ms": 7.5,
                        "normal_median_ms": 2600.0,
                        "normal_wave_makespan_median_ms": 1000.0,
                        "cancel_wave_makespan_median_ms": 1000.0,
                        "sibling_median_ms": 2600.0,
                        "normal_by_lane_median_ms": {"0": 1000.0, "3": 1000.0},
                        "sibling_by_lane_median_ms": {"3": 1000.0},
                    },
                    "candidate": {
                        "peak_mib": 2550.0,
                        "cancel_median_ms": 8.0,
                        "normal_median_ms": 2610.0,
                        "normal_wave_makespan_median_ms": 1180.0,
                        "cancel_wave_makespan_median_ms": 1180.0,
                        "sibling_median_ms": 2610.0,
                        "normal_by_lane_median_ms": {"0": 1010.0, "3": 1180.0},
                        "sibling_by_lane_median_ms": {"3": 1180.0},
                    },
                }
            },
        }
        aa_path = self.root / "aa.json"
        aa_path.write_text(json.dumps(aa_report), encoding="utf-8")

        base_cfg = {
            "tag": "base",
            "cold_ms": 4000.0,
            "warm_ms": 4000.0,
            "peak_mib": 2140.0,
            "cancel_ms": 7.5,
            "conc_cancel_ms": 7.5,
            "conc_normal_ms": 1000.0,
            "lane_normal_ms": {"0": 1000.0, "1": 1000.0, "2": 1000.0, "3": 1000.0},
            "text": "hello world",
        }
        # 1. Within A/A floor (+18 MiB <= 20*1.15=23 MiB, +15% <= 18*1.15=20.7%) -> exit 3 INCONCLUSIVE.
        cand_noisy = {
            **base_cfg,
            "tag": "cand",
            "peak_mib": 2158.0,
            "lane_normal_ms": {"0": 1000.0, "1": 1000.0, "2": 1000.0, "3": 1150.0},
        }
        res_inc = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_path),
                "--protection-mode",
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_noisy),
            },
        )
        self.assertEqual(res_inc.returncode, perf_gate.EXIT_INCONCLUSIVE, res_inc.stdout + res_inc.stderr)
        rep_inc = json.loads(res_inc.stdout)
        self.assertEqual(rep_inc["gate"]["verdict"], "INCONCLUSIVE_WITHIN_AA_NOISE")
        self.assertFalse(rep_inc["gate"]["passed"])
        self.assertEqual(
            rep_inc["gate"]["stop_decision"], "STOP_DO_NOT_EXPAND_WITHOUT_NEW_HYPOTHESIS"
        )
        inc_scopes = {item["scope"] for item in rep_inc["gate"]["inconclusive_within_aa_noise"]}
        self.assertEqual(
            inc_scopes,
            {
                "serial:unpinned|t=0|controlled",
                "cancel:unpinned|t=0",
                "concurrent:unpinned",
                "concurrent:unpinned:normal_wave",
                "concurrent:unpinned:cancel_wave",
                "concurrent:unpinned:lane3:normal",
                "concurrent:unpinned:lane3:sibling",
            },
        )
        self.assertEqual(rep_inc["concurrent_wavs"], [str(self.wav.resolve())])
        self.assertEqual(rep_inc["concurrent_budgets"], [8, 2, 0, 4])

        # 2. Exceeding A/A floor (+35 MiB > 23 MiB) -> hard exit 1 FAIL.
        cand_real_reg = {**base_cfg, "tag": "cand", "peak_mib": 2175.0}
        res_fail = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_path),
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_real_reg),
            },
        )
        self.assertEqual(res_fail.returncode, perf_gate.EXIT_FAIL, res_fail.stdout + res_fail.stderr)
        self.assertEqual(json.loads(res_fail.stdout)["gate"]["verdict"], "FAIL")

        # 3. Hard failure (isolation mismatch) is NEVER softened by A/A noise -> exit 1 FAIL.
        cand_hard = {**cand_noisy, "corrupt_iso": True}
        res_hard = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_path),
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps(cand_hard),
            },
        )
        self.assertEqual(res_hard.returncode, perf_gate.EXIT_FAIL, res_hard.stdout + res_hard.stderr)
        rep_hard = json.loads(res_hard.stdout)
        self.assertEqual(rep_hard["gate"]["verdict"], "FAIL")
        self.assertTrue(any("isolation mismatch" in f for f in rep_hard["gate"]["failures"]))

    def test_aa_calibrate_and_concurrent_cycles_warning(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        cfg = {
            "tag": "arm",
            "cold_ms": 500.0,
            "warm_ms": 500.0,
            "peak_mib": 500.0,
            "cancel_ms": 5.0,
            "conc_cancel_ms": 5.0,
            "conc_normal_ms": 500.0,
            "text": "ok",
        }
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-calibrate",
                "--concurrent-cycles",
                "50",
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(cfg), "FAKE_CAND_CFG": json.dumps(cfg)},
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        rep = json.loads(res.stdout)
        self.assertIn("aa_calibration", rep)
        self.assertTrue(
            any("exceeds default limit 48" in w for w in rep["gate"]["warnings"])
        )

    def test_aa_category_isolation_and_strict_report_validation(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_sha = perf_gate._sha256_file(str(base_bin))
        # Huge concurrent RSS noise (+/-80 MiB) with tight serial RSS noise (+/-1 MiB):
        # concurrent noise must NEVER mask a real +15 MiB serial RSS regression.
        aa_report = {
            "mode": "compare",
            "model": "funasr-nano",
            "backend": "cpu",
            "pack": str(self.pack),
            "wav": str(self.wav),
            "concurrent_wavs": [str(self.wav)],
            "concurrent_budgets": [8, 2, 0, 4],
            "probes": {
                "baseline_sha256": base_sha,
                "candidate_sha256": base_sha,
                "is_aa": True,
            },
            "serial": {
                "unpinned|t=0|controlled": {
                    "baseline": {"warm_median_ms": 4000.0, "peak_mib": 2140.0},
                    "candidate": {"warm_median_ms": 4000.0, "peak_mib": 2141.0},
                }
            },
            "concurrent": {
                "unpinned": {
                    "baseline": {"peak_mib": 2500.0, "cancel_median_ms": 7.0, "normal_median_ms": 2600.0},
                    "candidate": {"peak_mib": 2580.0, "cancel_median_ms": 7.5, "normal_median_ms": 2605.0},
                }
            },
        }
        aa_path = self.root / "aa_iso.json"
        aa_path.write_text(json.dumps(aa_report), encoding="utf-8")
        base_cfg = {
            "tag": "base",
            "cold_ms": 4000.0,
            "warm_ms": 4000.0,
            "peak_mib": 2140.0,
            "cancel_ms": 7.0,
            "conc_cancel_ms": 7.0,
            "conc_normal_ms": 1000.0,
            "text": "hello",
        }
        cand_cfg = {**base_cfg, "tag": "cand", "peak_mib": 2155.0}
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_path),
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_cfg)},
        )
        self.assertEqual(res.returncode, perf_gate.EXIT_FAIL, res.stdout + res.stderr)
        rep = json.loads(res.stdout)
        self.assertEqual(rep["gate"]["verdict"], "FAIL")
        self.assertTrue(any("memory/serial:" in f for f in rep["gate"]["failures"]))

        # Mismatched model in --aa-report must be rejected (exit 2).
        res_mismatch = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_path),
                "--skip-cancel",
                "--skip-concurrent",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_cfg)},
        )
        self.assertEqual(res_mismatch.returncode, perf_gate.EXIT_ERROR)
        self.assertIn("model mismatch", res_mismatch.stderr)

        # Hard truncation failure is never softened by A/A noise.
        cand_trunc = {**base_cfg, "tag": "cand", "truncated": 1}
        res_trunc = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_path),
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_trunc)},
        )
        self.assertEqual(res_trunc.returncode, perf_gate.EXIT_FAIL)
        self.assertTrue(any("truncation increased" in f for f in json.loads(res_trunc.stdout)["gate"]["failures"]))

    def test_rss_warm_fail_closed_missing_unverified_asymmetric_and_duplicate_stems(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "cold_ms": 500.0,
            "warm_ms": 500.0,
            "peak_mib": 1000.0,
            "cancel_ms": 5.0,
            "conc_cancel_ms": 5.0,
            "conc_normal_ms": 500.0,
            "text": "ok",
        }
        # 1. Probe exiting non-zero on unverified hwm_reset produces structured exit 1 FAIL (not exit 2).
        cand_unverified = {
            **base_cfg,
            "tag": "cand",
            "hwm_reset_supported": True,
            "hwm_reset_verified": False,
            "hwm_reset_exit_fail": True,
        }
        res1 = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--rss-split",
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_unverified)},
        )
        self.assertEqual(res1.returncode, perf_gate.EXIT_FAIL, res1.stdout + res1.stderr)
        self.assertTrue(
            any("HWM reset" in f for f in json.loads(res1.stdout)["gate"]["failures"])
        )

        # 2. Missing hwm_reset event -> hard FAIL.
        cand_missing = {**base_cfg, "tag": "cand", "omit_hwm_reset": True}
        res2 = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--rss-split",
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_missing)},
        )
        self.assertEqual(res2.returncode, perf_gate.EXIT_FAIL)
        self.assertTrue(any("missing hwm_reset event" in f for f in json.loads(res2.stdout)["gate"]["failures"]))

        # 3. Asymmetric reset (base unsupported, cand supported) -> hard FAIL.
        base_unsup = {**base_cfg, "hwm_reset_supported": False, "hwm_reset_verified": False}
        res3 = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--rss-split",
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_unsup), "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand"})},
        )
        self.assertEqual(res3.returncode, perf_gate.EXIT_FAIL)
        self.assertTrue(any("asymmetric post-warmup HWM reset" in f for f in json.loads(res3.stdout)["gate"]["failures"]))

        # 4. Duplicate --rss-wav stems across directories do not collide.
        d1 = self.root / "short"
        d2 = self.root / "long"
        d1.mkdir()
        d2.mkdir()
        w1 = d1 / "sample.wav"
        w2 = d2 / "sample.wav"
        w1.write_bytes(b"wav1")
        w2.write_bytes(b"wav2")
        res4 = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--rss-split",
                "--rss-wav",
                str(w1),
                "--rss-wav",
                str(w2),
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand"})},
        )
        self.assertEqual(res4.returncode, 0, res4.stdout + res4.stderr)
        rep4 = json.loads(res4.stdout)
        self.assertEqual(
            set(rep4["rss_cold"].keys()),
            {"unpinned|t=0|short/sample", "unpinned|t=0|long/sample"},
        )

        # 5. Mutually exclusive --rss-split and --skip-rss-split -> exit 2.
        res5 = self.run_cli(
            [
                "ship",
                "--probe",
                str(cand_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--rss-split",
                "--skip-rss-split",
            ],
            {"FAKE_CAND_CFG": json.dumps(base_cfg)},
        )
        self.assertEqual(res5.returncode, perf_gate.EXIT_ERROR)

    def test_scope_git_renames_dotfiles_grouped_imports_and_unmapped_families(self):
        import perf_gate_scope

        # 1. Verify dotfile normalization preserves leading dot (.github/ -> SKIPPED, .cargo/config.toml -> REQUIRED).
        c_gh = perf_gate_scope.build_verification_contract([".github/workflows/ci.yml", "./docs/a.md"])
        self.assertEqual(c_gh["classifications"][".github/workflows/ci.yml"], "docs_or_tooling_only")
        self.assertEqual(c_gh["cross_model_protection"]["status"], "SKIPPED")

        c_cargo = perf_gate_scope.build_verification_contract([".cargo/config.toml"])
        self.assertEqual(c_cargo["classifications"][".cargo/config.toml"], "shared_runtime")
        self.assertEqual(c_cargo["cross_model_protection"]["status"], "REQUIRED")

        # 2. Verify real temp git repo: rename reports BOTH old and new paths, untracked included, comments ignored,
        #    grouped `use crate::nn::{attn, encoder}` detected, unmapped family preserved.
        repo = self.root / "mini_repo"
        (repo / "crates/openasr-core/src/nn").mkdir(parents=True)
        (repo / "crates/openasr-core/src/models/alpha").mkdir(parents=True)
        (repo / "crates/openasr-core/src/models/beta").mkdir(parents=True)
        (repo / "crates/openasr-core/src/models/native_execution_services").mkdir(parents=True)
        (repo / "crates/openasr-core/src/nn/attn.rs").write_text("pub fn a() {}\n", encoding="utf-8")
        (repo / "crates/openasr-core/src/nn/encoder.rs").write_text("use super::{attn};\n", encoding="utf-8")
        (repo / "crates/openasr-core/src/models/alpha/exec.rs").write_text(
            "// comment mentioning crate::models::beta should be ignored\n"
            "use crate::models::native_execution_services::session;\n"
            "use crate::nn::{attn, encoder};\n",
            encoding="utf-8",
        )
        (repo / "crates/openasr-core/src/models/beta/exec.rs").write_text(
            "pub fn b() {}\n", encoding="utf-8"
        )
        (repo / "crates/openasr-core/src/models/native_execution_services/session.rs").write_text(
            "pub struct SessionPool;\n", encoding="utf-8"
        )
        subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e.st"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
        # Rename a shared file into beta/ AND add an untracked file in beta/
        subprocess.run(["git", "-C", str(repo), "checkout", "-b", "work"], check=True, capture_output=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "mv",
                "crates/openasr-core/src/models/native_execution_services/session.rs",
                "crates/openasr-core/src/models/beta/moved.rs",
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(repo), "commit", "-m", "mv"], check=True, capture_output=True)
        (repo / "crates/openasr-core/src/models/beta/new_untracked.rs").write_text("// new\n", encoding="utf-8")

        files_wt = perf_gate_scope.git_changed_files(repo, "main", include_worktree=True)
        self.assertIn("crates/openasr-core/src/models/native_execution_services/session.rs", files_wt)
        self.assertIn("crates/openasr-core/src/models/beta/moved.rs", files_wt)
        self.assertIn("crates/openasr-core/src/models/beta/new_untracked.rs", files_wt)
        files_committed = perf_gate_scope.git_changed_files(repo, "main", include_worktree=False)
        self.assertNotIn("crates/openasr-core/src/models/beta/new_untracked.rs", files_committed)

        # Because the old shared path was preserved by --no-renames, scope MUST flag REQUIRED for unmapped `alpha`!
        contract = perf_gate_scope.build_verification_contract(files_wt, repo=repo, base_ref="main")
        self.assertEqual(contract["cross_model_protection"]["status"], "REQUIRED")
        self.assertEqual(contract["cross_model_protection"]["models"], ["alpha"])
        self.assertEqual(contract["target_models"], ["beta"])
        self.assertTrue(contract["rss_split"]["required_for_ship"])

        # Isolated change to beta only (comment in alpha does NOT create fake dependency on beta).
        c_beta = perf_gate_scope.build_verification_contract(
            ["crates/openasr-core/src/models/beta/exec.rs"], repo=repo
        )
        self.assertEqual(c_beta["cross_model_protection"]["status"], "SKIPPED")
        self.assertEqual(c_beta["target_models"], ["beta"])

    def test_aa_identity_per_cell_matching_and_absolute_cancel_ceiling(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_sha = perf_gate._sha256_file(str(base_bin))
        cand_sha = perf_gate._sha256_file(str(cand_bin))
        self.assertNotEqual(base_sha, cand_sha)

        base_cfg = {
            "tag": "base",
            "cold_ms": 4000.0,
            "warm_ms": 4000.0,
            "peak_mib": 2000.0,
            "cancel_ms": 28.0,
            "conc_cancel_ms": 52.0,
            "conc_normal_ms": 1000.0,
            "lane_normal_ms": {"0": 1000.0, "1": 1000.0, "2": 1000.0, "3": 1000.0},
            "text": "hello",
        }
        # 1. Ordinary A/B compare report (distinct probe SHAs, is_aa=false) MUST be rejected as --aa-report.
        ab_report = {
            "mode": "compare",
            "model": "funasr-nano",
            "backend": "cpu",
            "pack": str(self.pack),
            "wav": str(self.wav),
            "probes": {
                "baseline_sha256": base_sha,
                "candidate_sha256": cand_sha,
                "is_aa": False,
            },
            "serial": {
                "unpinned|t=0|controlled": {
                    "baseline": {"warm_median_ms": 4000.0, "peak_mib": 2000.0},
                    "candidate": {"warm_median_ms": 4000.0, "peak_mib": 2050.0},
                }
            },
        }
        ab_path = self.root / "ab_not_aa.json"
        ab_path.write_text(json.dumps(ab_report), encoding="utf-8")
        res_ab = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(ab_path),
                "--skip-cancel",
                "--skip-concurrent",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand"})},
        )
        self.assertEqual(res_ab.returncode, perf_gate.EXIT_ERROR)
        self.assertIn("refusing to use an A/B report", res_ab.stderr)

        # 2. Valid A/A report covering ONLY t=0 and lane 3 must NOT mask regressions on t=8 or lane 2,
        #    and MUST NOT soften concurrent abs > 50ms or serial crossing abs > 30ms.
        aa_scoped = {
            "mode": "compare",
            "model": "funasr-nano",
            "backend": "cpu",
            "pack": str(self.pack),
            "wav": str(self.wav),
            "concurrent_wavs": [str(self.wav)],
            "concurrent_budgets": [8, 2, 0, 4],
            "probes": {
                "baseline_sha256": base_sha,
                "candidate_sha256": base_sha,
                "is_aa": True,
            },
            "serial": {
                "unpinned|t=0|controlled": {
                    "baseline": {"warm_median_ms": 4000.0, "peak_mib": 2000.0},
                    "candidate": {"warm_median_ms": 4000.0, "peak_mib": 2025.0},
                }
            },
            "cancel": {
                "unpinned|t=0": {
                    "baseline": {"cancel_median_ms": 20.0, "peak_mib": 2000.0},
                    "candidate": {"cancel_median_ms": 30.0, "peak_mib": 2000.0},
                }
            },
            "concurrent": {
                "unpinned": {
                    "baseline": {
                        "peak_mib": 2000.0,
                        "cancel_median_ms": 40.0,
                        "normal_median_ms": 1000.0,
                        "normal_by_lane_median_ms": {"3": 1000.0},
                    },
                    "candidate": {
                        "peak_mib": 2000.0,
                        "cancel_median_ms": 48.0,
                        "normal_median_ms": 1000.0,
                        "normal_by_lane_median_ms": {"3": 1200.0},
                    },
                }
            },
        }
        aa_path = self.root / "aa_scoped.json"
        aa_path.write_text(json.dumps(aa_scoped), encoding="utf-8")

        # 2a. Budget t=8 RSS +18 MiB has NO A/A cell for t=8 (only t=0 was calibrated) -> FAIL!
        res_budget = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--budgets",
                "8",
                "--aa-report",
                str(aa_path),
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {
                "FAKE_BASE_CFG": json.dumps(base_cfg),
                "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand", "peak_mib": 2018.0}),
            },
        )
        self.assertEqual(res_budget.returncode, perf_gate.EXIT_FAIL, res_budget.stdout + res_budget.stderr)

        # 2b. Lane 2 starving (+120% > +100% starvation guard) has NO A/A entry (only lane 3 had +20% jitter)
        #     + normal/cancel wave makespan +120% has NO A/A entry + concurrent cancel 53ms > 50ms abs
        #     (delta +1ms <= 8ms A/A) + serial cancel 28->35ms crossing 30ms abs (delta +7ms <= 10ms A/A):
        #     ALL must stay hard FAIL!
        cand_breach = {
            **base_cfg,
            "tag": "cand",
            "cancel_ms": 35.0,
            "conc_cancel_ms": 53.0,
            "lane_normal_ms": {"0": 1000.0, "1": 1000.0, "2": 2200.0, "3": 1000.0},
        }
        res_abs = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_path),
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_breach)},
        )
        self.assertEqual(res_abs.returncode, perf_gate.EXIT_FAIL, res_abs.stdout + res_abs.stderr)
        joined = "\n".join(json.loads(res_abs.stdout)["gate"]["failures"])
        self.assertIn("cancel/unpinned|t=0: median 35.00ms", joined)
        self.assertIn("exceeds absolute ceiling", joined)
        self.assertIn("normal-wave makespan regressed +120.00%", joined)
        self.assertIn("lane 2 normal-wave latency regressed +120.00%", joined)

        # 3. External --aa-report MUST reject mismatched concurrent_wavs, mismatched
        #    concurrent_budgets, or missing concurrent scenario metadata when concurrent runs.
        other_wav = self.root / "zh.wav"
        other_wav.write_bytes(b"RIFF")
        res_bad_wavs = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--concurrent-wav",
                str(self.wav),
                "--concurrent-wav",
                str(other_wav),
                "--aa-report",
                str(aa_path),
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand"})},
        )
        self.assertEqual(res_bad_wavs.returncode, perf_gate.EXIT_ERROR)
        self.assertIn("concurrent_wavs mismatch", res_bad_wavs.stderr)

        res_bad_budgets = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--concurrent-budgets",
                "4,4,4,4",
                "--aa-report",
                str(aa_path),
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand"})},
        )
        self.assertEqual(res_bad_budgets.returncode, perf_gate.EXIT_ERROR)
        self.assertIn("concurrent_budgets mismatch", res_bad_budgets.stderr)

        aa_missing_meta = {k: v for k, v in aa_scoped.items() if k != "concurrent_wavs"}
        aa_missing_path = self.root / "aa_missing_conc_meta.json"
        aa_missing_path.write_text(json.dumps(aa_missing_meta), encoding="utf-8")
        res_missing_meta = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_missing_path),
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand"})},
        )
        self.assertEqual(res_missing_meta.returncode, perf_gate.EXIT_ERROR)
        self.assertIn("concurrent_wavs mismatch", res_missing_meta.stderr)

        aa_missing_budgets = {k: v for k, v in aa_scoped.items() if k != "concurrent_budgets"}
        aa_missing_budgets_path = self.root / "aa_missing_conc_budgets.json"
        aa_missing_budgets_path.write_text(json.dumps(aa_missing_budgets), encoding="utf-8")
        res_missing_budgets = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--aa-report",
                str(aa_missing_budgets_path),
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps({**base_cfg, "tag": "cand"})},
        )
        self.assertEqual(res_missing_budgets.returncode, perf_gate.EXIT_ERROR)
        self.assertIn("concurrent_budgets mismatch", res_missing_budgets.stderr)

    def test_protection_mode_rejects_serial_latency_regression(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "cold_ms": 4000.0,
            "warm_ms": 4000.0,
            "peak_mib": 2100.0,
            "cancel_ms": 7.5,
            "conc_cancel_ms": 7.5,
            "conc_normal_ms": 2500.0,
            "text": "hello world",
        }
        # Candidate serial latency doubled (4000ms -> 8000ms) while memory/cancel/concurrent stay flat.
        cand_slow = {**base_cfg, "tag": "cand", "warm_ms": 8000.0}
        res = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "funasr-nano",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--protection-mode",
                "--skip-cancel",
                "--skip-concurrent",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_slow)},
        )
        self.assertEqual(res.returncode, perf_gate.EXIT_FAIL, res.stdout + res.stderr)
        rep = json.loads(res.stdout)
        self.assertEqual(rep["gate"]["verdict"], "FAIL")
        self.assertTrue(
            any("protection serial latency regressed +100.00%" in f for f in rep["gate"]["failures"])
        )

    def test_strict_fp16_qa_checks_both_error_rate_and_normalized_transcript(self):
        # Identical error_rate (73/986 edits each), but different normalized text ->
        # strict FP16 MUST FAIL while bounded Q8 may pass.
        report = {
            "mode": "compare",
            "host_os": "linux",
            "serial": {},
            "cancel": {},
            "concurrent": {},
            "qa": {
                "zh-300s": {
                    "lang": "zh",
                    "baseline": {
                        "truncated": 0,
                        "text": "甲乙丙丁",
                        "norm_text": "甲乙丙丁",
                        "error_rate": 0.074037,
                    },
                    "candidate": {
                        "truncated": 0,
                        "text": "甲乙戊丁",
                        "norm_text": "甲乙戊丁",
                        "error_rate": 0.074037,
                    },
                }
            },
        }
        fp16_gate = perf_gate.evaluate_gate(report, perf_gate.GateBudgets(allow_q8_bounded=False))
        self.assertFalse(fp16_gate["passed"])
        self.assertEqual(fp16_gate["verdict"], "FAIL")
        self.assertIn("qa/zh-300s: normalized transcript diverged", fp16_gate["failures"])

        q8_gate = perf_gate.evaluate_gate(report, perf_gate.GateBudgets(allow_q8_bounded=True))
        self.assertTrue(q8_gate["passed"])
        self.assertEqual(q8_gate["verdict"], "PASS")

    def test_concurrent_wave_makespan_aggregate_and_independent_starvation_guard(self):
        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "cold_ms": 3000.0,
            "warm_ms": 3000.0,
            "peak_mib": 2000.0,
            "cancel_ms": 10.0,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 1000.0,
            "lane_normal_ms": {"0": 4000.0, "1": 1000.0, "2": 1000.0, "3": 500.0},
            "lane_sibling_ms": {"1": 1000.0, "2": 1000.0, "3": 500.0},
            "text": "hello world",
        }

        # 1. Bounded-slot shift: makespan & aggregate improve in both normal and cancel waves,
        #    while lane 3 waits mildly (+55% <= +100% starvation guard) -> PASS!
        cand_shift_ok = {
            **base_cfg,
            "tag": "cand",
            "lane_normal_ms": {"0": 3500.0, "1": 900.0, "2": 950.0, "3": 775.0},
            "lane_sibling_ms": {"1": 850.0, "2": 900.0, "3": 775.0},
        }
        res_ok = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "whisper-base",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_shift_ok)},
        )
        self.assertEqual(res_ok.returncode, perf_gate.EXIT_PASS, res_ok.stdout + res_ok.stderr)
        rep_ok = json.loads(res_ok.stdout)
        self.assertEqual(rep_ok["gate"]["verdict"], "PASS")
        comp_ok = rep_ok["gate"]["comparisons"]["concurrent"]["unpinned"]
        self.assertAlmostEqual(comp_ok["normal_wave_makespan_delta_pct"], -12.5, places=1)
        self.assertAlmostEqual(comp_ok["cancel_wave_makespan_delta_pct"], -10.0, places=1)
        self.assertAlmostEqual(comp_ok["normal_by_lane_delta_pct"]["3"], 55.0, places=1)

        # 2. Short-request starvation hidden inside a long wave:
        #    lane 0 stays 4000ms (makespan 0%, aggregate median -2.5%),
        #    but short lane 3 starves from 500ms -> 1500ms (+200% > +100%) -> FAIL!
        cand_starved = {
            **base_cfg,
            "tag": "cand",
            "lane_normal_ms": {"0": 4000.0, "1": 850.0, "2": 900.0, "3": 1500.0},
            "lane_sibling_ms": {"1": 900.0, "2": 950.0, "3": 500.0},
        }
        res_starved = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "whisper-base",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_starved)},
        )
        self.assertEqual(res_starved.returncode, perf_gate.EXIT_FAIL, res_starved.stdout + res_starved.stderr)
        joined_starved = "\n".join(json.loads(res_starved.stdout)["gate"]["failures"])
        self.assertIn("lane 3 normal-wave latency regressed +200.00%", joined_starved)
        self.assertIn("starvation guard <=+100.0%", joined_starved)

        # 3. Normal waves improve, but cancel-wave makespan regresses +40% (like Moonshine Base FP16) ->
        #    separate normal vs cancel wave evaluation MUST FAIL!
        cand_bad_cancel_wave = {
            **base_cfg,
            "tag": "cand",
            "lane_normal_ms": {"0": 3200.0, "1": 800.0, "2": 800.0, "3": 450.0},
            "lane_sibling_ms": {"1": 1400.0, "2": 900.0, "3": 500.0},
        }
        res_cw = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "moonshine-base",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_bad_cancel_wave)},
        )
        self.assertEqual(res_cw.returncode, perf_gate.EXIT_FAIL, res_cw.stdout + res_cw.stderr)
        joined_cw = "\n".join(json.loads(res_cw.stdout)["gate"]["failures"])
        self.assertIn("cancel-wave makespan regressed +40.00%", joined_cw)

        # 4. Rotating single-lane spike across waves: every lane's median is 900ms (-10%),
        #    yet EVERY normal wave takes 1500ms (+50% makespan). True per-wave makespan MUST catch it!
        base_rot = {
            **base_cfg,
            "lane_normal_ms": {"0": 1000.0, "1": 1000.0, "2": 1000.0, "3": 1000.0},
            "lane_sibling_ms": {"1": 1000.0, "2": 1000.0, "3": 1000.0},
        }
        cand_rot = {
            **base_rot,
            "tag": "cand",
            "cycle_lane_ms": {
                "2": {"0": 1500.0, "1": 900.0, "2": 900.0, "3": 900.0},
                "4": {"0": 900.0, "1": 1500.0, "2": 900.0, "3": 900.0},
                "6": {"0": 900.0, "1": 900.0, "2": 1500.0, "3": 900.0},
            },
        }
        res_rot = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "cohere-transcribe-03-2026",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--concurrent-cycles",
                "6",
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_rot), "FAKE_CAND_CFG": json.dumps(cand_rot)},
        )
        self.assertEqual(res_rot.returncode, perf_gate.EXIT_FAIL, res_rot.stdout + res_rot.stderr)
        rep_rot = json.loads(res_rot.stdout)
        self.assertEqual(rep_rot["concurrent"]["unpinned"]["candidate"]["normal_by_lane_median_ms"], {"0": 900.0, "1": 900.0, "2": 900.0, "3": 900.0})
        self.assertEqual(rep_rot["concurrent"]["unpinned"]["candidate"]["normal_wave_makespan_median_ms"], 1500.0)
        self.assertIn("normal-wave makespan regressed +50.00%", "\n".join(rep_rot["gate"]["failures"]))

    def test_concurrent_wave_integrity_extreme_tail_decimal_boundary_and_protection_mode(self):
        # 1. Exact decimal boundary: 8000 -> 8800ms (+10.0% exact, where float 100*(8800/8000-1) > 10.0)
        #    and 300 -> 600ms (+100.0% exact) MUST PASS; +0.1ms above boundary MUST FAIL.
        self.assertFalse(perf_gate._exceeds_rel_pct(8000.0, 8800.0, 10.0))
        self.assertTrue(perf_gate._exceeds_rel_pct(8000.0, 8800.1, 10.0))
        self.assertFalse(perf_gate._exceeds_rel_pct(300.0, 600.0, 100.0))
        self.assertTrue(perf_gate._exceeds_rel_pct(300.0, 600.1, 100.0))

        base_bin = self.make_wrapper("base", "FAKE_BASE_CFG")
        cand_bin = self.make_wrapper("cand", "FAKE_CAND_CFG")
        base_cfg = {
            "tag": "base",
            "cold_ms": 2000.0,
            "warm_ms": 2000.0,
            "peak_mib": 1500.0,
            "cancel_ms": 10.0,
            "conc_cancel_ms": 10.0,
            "conc_normal_ms": 1000.0,
            "lane_normal_ms": {"0": 8000.0, "1": 2000.0, "2": 1000.0, "3": 300.0},
            "lane_sibling_ms": {"1": 2000.0, "2": 1000.0, "3": 300.0},
            "text": "hello world",
        }
        cand_exact_boundary = {
            **base_cfg,
            "tag": "cand",
            "lane_normal_ms": {"0": 8800.0, "1": 2200.0, "2": 1100.0, "3": 600.0},
            "lane_sibling_ms": {"1": 2200.0, "2": 1100.0, "3": 600.0},
        }
        res_exact = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "whisper-base",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_exact_boundary)},
        )
        self.assertEqual(res_exact.returncode, perf_gate.EXIT_PASS, res_exact.stdout + res_exact.stderr)

        # 2. Extreme single-request tail spike (300ms -> 7000ms once out of 3 normal waves):
        #    wave makespan stays 8000ms (0%), aggregate median stays 0%, lane 3 median stays 300ms (0%),
        #    yet extreme tail guard MUST catch 300ms -> 7000ms (+2233%, +6700ms)!
        cand_tail_spike = {
            **base_cfg,
            "tag": "cand",
            "cycle_lane_ms": {
                "2": {"0": 8000.0, "1": 2000.0, "2": 1000.0, "3": 300.0},
                "4": {"0": 8000.0, "1": 2000.0, "2": 1000.0, "3": 300.0},
                "6": {"0": 8000.0, "1": 2000.0, "2": 1000.0, "3": 7000.0},
            },
        }
        res_tail = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "whisper-base",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--concurrent-cycles",
                "6",
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_tail_spike)},
        )
        self.assertEqual(res_tail.returncode, perf_gate.EXIT_FAIL, res_tail.stdout + res_tail.stderr)
        joined_tail = "\n".join(json.loads(res_tail.stdout)["gate"]["failures"])
        self.assertIn("lane 3 normal-wave max tail regressed +2233.33%", joined_tail)

        # Minor 300ms -> 850ms single jitter (+550ms < +1000ms floor) must NOT false-positive.
        cand_minor_jitter = {
            **base_cfg,
            "tag": "cand",
            "cycle_lane_ms": {
                "2": {"0": 8000.0, "1": 2000.0, "2": 1000.0, "3": 300.0},
                "4": {"0": 8000.0, "1": 2000.0, "2": 1000.0, "3": 300.0},
                "6": {"0": 8000.0, "1": 2000.0, "2": 1000.0, "3": 850.0},
            },
        }
        res_minor = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "whisper-base",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--concurrent-cycles",
                "6",
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_minor_jitter)},
        )
        self.assertEqual(res_minor.returncode, perf_gate.EXIT_PASS, res_minor.stdout + res_minor.stderr)

        # 3. --protection-mode preserves strict <= +10% per-lane protection on already-migrated models,
        #    whereas normal migration mode allows +35% single-lane shift when makespan/median improve.
        cand_lane_shift = {
            **base_cfg,
            "tag": "cand",
            "lane_normal_ms": {"0": 7500.0, "1": 1800.0, "2": 900.0, "3": 405.0},
            "lane_sibling_ms": {"1": 1800.0, "2": 900.0, "3": 405.0},
        }
        res_mig = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_lane_shift)},
        )
        self.assertEqual(res_mig.returncode, perf_gate.EXIT_PASS, res_mig.stdout + res_mig.stderr)

        res_prot = self.run_cli(
            [
                "fast",
                "--probe",
                str(cand_bin),
                "--baseline-probe",
                str(base_bin),
                "--model",
                "qwen3-asr-0.6b",
                "--pack",
                str(self.pack),
                "--wav",
                str(self.wav),
                "--protection-mode",
                "--skip-cancel",
                "--json",
            ],
            {"FAKE_BASE_CFG": json.dumps(base_cfg), "FAKE_CAND_CFG": json.dumps(cand_lane_shift)},
        )
        self.assertEqual(res_prot.returncode, perf_gate.EXIT_FAIL, res_prot.stdout + res_prot.stderr)
        joined_prot = "\n".join(json.loads(res_prot.stdout)["gate"]["failures"])
        self.assertIn("lane 3 normal-wave latency regressed +35.00%", joined_prot)
        self.assertIn("protection budget <=+10.0%", joined_prot)

        # 4. Per-(group, cycle) wave lane-set integrity: missing normal lane 0, missing sibling lane 1,
        #    duplicate lane, missing cycle, or mixed phases in one cycle MUST hard-FAIL.
        def make_valid_runs():
            runs = [
                {"phase": "serial_ref", "lane": i, "cycle": 0, "engine_ms": 100.0, "text": f"l{i}", "truncated": 0}
                for i in range(4)
            ]
            runs.append({"phase": "concurrent_cancel", "lane": 0, "cycle": 1, "canceled": True, "cancel_latency_ms": 5.0})
            for i in (1, 2, 3):
                runs.append({"phase": "concurrent_sibling", "lane": i, "cycle": 1, "engine_ms": 100.0, "text": f"l{i}", "truncated": 0})
            for i in range(4):
                runs.append({"phase": "concurrent_normal", "lane": i, "cycle": 2, "engine_ms": 100.0, "text": f"l{i}", "truncated": 0})
            runs.append({"phase": "recovery", "lane": 0, "cycle": 3, "engine_ms": 100.0, "text": "l0", "truncated": 0})
            return runs

        valid_sum = perf_gate.summarize_concurrent_records([{"runs": make_valid_runs(), "peak_mib": 100.0}])
        self.assertEqual(valid_sum["wave_integrity_errors"], [])

        malformed_cases = [
            ("drop_normal_lane0", [r for r in make_valid_runs() if not (r["phase"] == "concurrent_normal" and r["lane"] == 0)]),
            ("drop_sibling_lane1", [r for r in make_valid_runs() if not (r["phase"] == "concurrent_sibling" and r["lane"] == 1)]),
            ("duplicate_lane", make_valid_runs() + [{"phase": "concurrent_normal", "lane": 2, "cycle": 2, "engine_ms": 100.0, "text": "l2", "truncated": 0}]),
            ("missing_cycle", [({**r, "cycle": None} if (r["phase"] == "concurrent_normal" and r["lane"] == 0) else r) for r in make_valid_runs()]),
            ("mixed_phase_cycle", [({**r, "cycle": 1} if (r["phase"] == "concurrent_normal" and r["lane"] == 3) else r) for r in make_valid_runs()]),
        ]
        for label, bad_runs in malformed_cases:
            bad_sum = perf_gate.summarize_concurrent_records([{"runs": bad_runs, "peak_mib": 100.0}])
            self.assertTrue(bad_sum["wave_integrity_errors"], f"{label} should record wave_integrity_errors")
            rep = {
                "mode": "compare",
                "host_os": "linux",
                "serial": {},
                "cancel": {},
                "concurrent": {"unpinned": {"baseline": valid_sum, "candidate": bad_sum}},
            }
            gate = perf_gate.evaluate_gate(rep, perf_gate.GateBudgets())
            self.assertEqual(gate["verdict"], "FAIL", f"{label} must FAIL")
            self.assertTrue(
                any("wave integrity error" in f for f in gate["failures"]),
                f"{label} expected wave integrity error in {gate['failures']}",
            )


if __name__ == "__main__":
    unittest.main()
