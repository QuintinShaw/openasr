import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

import bench
import perf_gate


FAKE_PROBE_SCRIPT = """#!/usr/bin/env python3
import hashlib, json, os, sys

cfg = json.loads(os.environ[sys.argv[1]])
args = sys.argv[2:]
mode = "serial"
threads = 0
wavs = []
runs = 3
warmup = 1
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
    for w in range(warmup):
        emit_run(run=w, lane=0, cycle=0, phase="warmup", engine_ms=cfg["cold_ms"],
                 budget=threads, controlled=controlled, canceled=False,
                 hwm_kib=int(cfg["peak_mib"] * 1024), truncated=cfg.get("truncated", 0),
                 text=cfg["text"])
    for r in range(runs):
        txt = cfg["flaky_text"] if (cfg.get("flaky_text") and r == runs - 1) else cfg["text"]
        emit_run(run=warmup + r, lane=0, cycle=r + 1, phase="warm", engine_ms=cfg["warm_ms"],
                 budget=threads, controlled=controlled, canceled=False,
                 hwm_kib=int(cfg["peak_mib"] * 1024), truncated=cfg.get("truncated", 0),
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
        self.assertIn("lane 0 concurrent normal-request latency regressed +15.00%", joined)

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
        self.assertIn("lane 3 concurrent normal-request latency regressed +25.00%", joined)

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


if __name__ == "__main__":
    unittest.main()
