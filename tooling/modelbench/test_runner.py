"""Synthetic local subprocess tests; no models or external services."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import runner


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "plan.json"
        self.state = self.root / "state"
        self.trace = self.root / "trace"
        self.jobs = []
        for name in ("candidate", "reference"):
            (self.root / name).write_text("a")
            code = (
                "import sys; from pathlib import Path; "
                "Path('trace').open('a').write(sys.argv[1] + ' '); "
                "print('progress'); print('details', file=sys.stderr); "
                "print('{\"metrics\":{\"rtf\":0.1},\"samples\":[1,2]}')"
            )
            self.jobs.append(dict(id=name, argv=[sys.executable, "-c", code, name], inputs=[name]))
        self.plan = dict(conditions={"device": "synthetic"}, jobs=self.jobs)
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.plan))

    def cli(self, *args, expected=0):
        result = subprocess.run(
            [sys.executable, "-B", runner.__file__, "run", self.path, "--state", "state", *args],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def rows(self):
        return runner.inspect_jobs(self.path, Path("state"))

    def statuses(self):
        return [row["status"] for row in self.rows()]

    def test_selection_resume_and_independent_reference(self):
        self.assertEqual(self.statuses(), ["missing", "missing"])
        self.assertFalse(self.state.exists())
        self.cli("--id", "reference", "--id", "reference")
        self.assertEqual(self.statuses(), ["missing", "valid"])
        self.cli("--resume")
        self.assertEqual(self.trace.read_text(), "reference candidate ")
        candidate = self.rows()[0]
        self.assertEqual(candidate["result"], {"metrics": {"rtf": 0.1}, "samples": [1, 2]})
        self.assertEqual(candidate["job"], self.jobs[0])
        self.assertGreater(candidate["elapsed_s"], 0)
        (self.root / "candidate").write_text("b")
        self.assertEqual(self.statuses(), ["stale", "valid"])
        self.cli("--resume")
        self.assertEqual(self.trace.read_text(), "reference candidate candidate ")
        self.jobs[0]["precision"] = "fp32"
        self.save()
        self.assertEqual(self.statuses(), ["stale", "valid"])
        self.plan["conditions"]["device"] = "other"
        self.save()
        self.assertEqual(self.statuses(), ["stale", "stale"])
        self.cli("--resume")
        self.assertTrue(self.trace.read_text().endswith("candidate reference "))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="synthetic-device"):
            self.assertEqual(self.statuses(), ["stale", "stale"])

    def test_ggml_environment_invalidates_resume(self):
        keys = ("OPENASR_GGML_CPU_THREADS", "OPENASR_GGML_BACKEND",
                "OPENASR_GGML_USE_SCHEDULER", "OPENASR_GGML_CPU_ACCELERATOR")
        with patch.dict(os.environ):
            for key in keys:
                os.environ.pop(key, None)
            os.environ[keys[0]] = "4"
            self.cli()
            self.assertEqual(self.statuses(), ["valid", "valid"])
            os.environ[keys[0]] = "8"
            self.assertEqual(self.statuses(), ["stale", "stale"])
            self.cli("--resume")
            self.assertEqual(self.statuses(), ["valid", "valid"])
            self.assertEqual(self.trace.read_text(), "candidate reference candidate reference ")
            self.cli("--resume")
            self.assertEqual(self.trace.read_text(), "candidate reference candidate reference ")
            del os.environ[keys[0]]
            self.assertEqual(self.statuses(), ["stale", "stale"])
            os.environ[keys[0]] = "8"
            for key in keys[1:]:
                for value in ("1", ""):
                    os.environ[key] = value
                    self.assertEqual(self.statuses(), ["stale", "stale"])
                del os.environ[key]
                self.assertEqual(self.statuses(), ["valid", "valid"])

    @unittest.skipUnless(os.name == "posix", "local executable script")
    def test_executable_change_and_missing_dependency(self):
        program = self.root / "tool"
        program.write_text("#!/bin/sh\necho '{\"metrics\":{\"rtf\":1}}'\n")
        program.chmod(0o700)
        self.jobs[0]["argv"] = ["./tool"]
        self.save()
        self.cli()
        self.assertEqual(self.rows()[0]["result"], {"metrics": {"rtf": 1}})
        program.write_text("#!/bin/sh\necho '[]'\n")
        self.assertEqual(self.statuses(), ["stale", "valid"])
        (self.root / "reference").unlink()
        self.assertEqual(self.statuses(), ["stale", "stale"])

    @unittest.skipUnless(os.name == "posix", "requires change time")
    def test_shared_digest_is_per_call(self):
        self.jobs[1]["inputs"] = ["candidate"]
        self.save()
        path = self.root / "candidate"
        if not path.stat().st_ctime_ns % 1_000_000_000:
            self.skipTest("whole-second change time")
        args = ["run", str(self.path), "--state", "state"]
        with patch.object(runner, "_digest", wraps=runner._digest) as digest:
            for count, invoke in enumerate((lambda: runner.main(args), self.rows, self.rows), 1):
                invoke()
                self.assertEqual(sum(c.args[0] == path for c in digest.call_args_list), count)

    def test_unreliable_stamp_rehashes(self):
        cache = {}
        path = self.root / "candidate"
        with patch.object(runner, "_stamp", return_value=(1, 0, 1, 10, 10)):
            before = runner._input_digest(path, cache)
            path.write_text("b")
            self.assertNotEqual(before, runner._input_digest(path, cache))

    def test_changed_input_during_execution(self):
        self.jobs[0]["argv"][2] = (
            "import os; from pathlib import Path; p = Path('candidate'); t = p.stat().st_mtime_ns; "
            "p.write_text('b'); os.utime(p, ns=(t, t)); print('{\"metrics\":{\"rtf\":1}}')"
        )
        self.jobs[1]["inputs"] = ["candidate"]
        self.save()
        self.cli(expected=1)
        self.assertEqual(self.statuses(), ["stale", "valid"])

    def test_corrupt_evidence(self):
        self.cli()
        directory = runner._directory(self.state, self.jobs[0])
        for name in ("stdout", "stderr", "record"):
            (directory / name).write_bytes(b"damaged")
            self.assertEqual(self.statuses(), ["stale", "valid"])
            self.assertIsNone(self.rows()[0]["result"])
            self.cli("--resume")
            self.assertEqual(self.statuses(), ["valid", "valid"])
        (directory / "stdout").unlink()
        self.assertEqual(self.statuses(), ["stale", "valid"])

    def test_timeout_nonzero_and_invalid_output_do_not_block_other_jobs(self):
        self.jobs[0]["timeout_s"] = 0.5
        for code in ("import time; time.sleep(60)", "print('{}'); exit(3)", "print('{}')",
                     "print('{}'); print('bad')", "print('[]')", "print('{\"x\":NaN}')"):
            self.jobs[0]["argv"][2] = code
            self.save()
            self.cli("--resume", expected=1)
            self.assertEqual(self.statuses(), ["failed", "valid"])
            self.assertIsNone(self.rows()[0]["result"])
            self.assertGreater(self.rows()[0]["elapsed_s"], 0)
        self.assertEqual(self.trace.read_text(), "reference ")

    def test_resume_retries_failure_with_identical_plan(self):
        self.jobs[0]["argv"][2] = (
            "from pathlib import Path; marker = Path('attempted'); "
            "retry = marker.exists(); marker.touch(); print('{\"metrics\":{\"rtf\":1}}'); raise SystemExit(not retry)"
        )
        self.save()
        self.cli(expected=1)
        self.assertEqual(self.statuses(), ["failed", "valid"])
        directory = runner._directory(self.state, self.jobs[0])
        previous = {p.name: p.read_bytes() for p in directory.iterdir()}
        self.cli("--resume")
        archived, = (self.state / "history" / directory.name).iterdir()
        self.assertEqual({p.name: p.read_bytes() for p in archived.iterdir()}, previous)
        self.assertEqual(self.statuses(), ["valid", "valid"])
        self.assertEqual(self.trace.read_text(), "reference ")

    def test_state_lock(self):
        self.state.mkdir()
        with (self.state / ".lock").open("a+b") as lock:
            runner._lock(lock)
            self.cli(expected=2)
            self.assertFalse(self.trace.exists())
        self.cli()

    def test_reject_invalid_before_launch(self):
        self.cli("--id", "candidate", "--id", "unknown", expected=2)
        for invalid in (dict(timeout_s=0), dict(id="candidate"), dict(argv="not argv")):
            self.jobs[1] = dict(id="reference", argv=[sys.executable], inputs=[]) | invalid
            self.save()
            self.cli(expected=2)
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main()
