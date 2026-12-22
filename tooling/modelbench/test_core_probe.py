import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import core_probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.binary = self.root / 'fake-cli.py'
        self.pack = self.root / 'model.oasr'
        self.audio = self.root / 'audio.wav'
        self.reference = self.root / 'reference.txt'
        for p in (self.pack, self.audio, self.reference):
            p.write_text('synthetic')
        self.args = argparse.Namespace(binary=self.binary, family='f😀', quant='q', pack=self.pack,
                                       audio=self.audio, backend='cpu', runs=3, reference=self.reference)

    def invoke(self, source):
        # Only wrap the fake executable: do not rely on a shell or shebang on Windows.
        self.binary.write_text(source, encoding='utf-8')
        run = subprocess.run
        with patch.object(core_probe.subprocess, 'run', lambda cmd, **kw: run([sys.executable, *cmd], **kw)):
            return core_probe.probe(self.args)

    def test_job_and_success(self):
        job = core_probe.make_job('x', str(self.binary), 'f😀', 'q', str(self.pack),
                                  str(self.audio), 'cpu', reference=str(self.reference))
        self.assertEqual(job['id'], 'x')
        self.assertEqual(job['argv'][0], sys.executable)
        self.assertTrue(all(Path(p).is_absolute() for p in job['inputs']))
        with patch.dict(os.environ, OPENASR_HOME=str(self.root / 'real'), REAL_HOME=str(self.root / 'real')):
            output = self.invoke('''
import json, os, pathlib, sys, tomllib
args = sys.argv[1:]
assert args[0] == "bench-suite" and args[-2:] == ["--run-single-entry", "probe"]
assert os.environ["OPENASR_HOME"] != os.environ.get("REAL_HOME")
assert pathlib.Path(os.environ["OPENASR_HOME"]).is_dir()
assert os.environ["OPENASR_GGML_BACKEND"] == "cpu"
assert os.environ["OPENASR_BENCH_SUITE_CAPTURE_TRANSCRIPT"] == "1"
c = tomllib.loads(pathlib.Path(args[args.index("--config")+1]).read_text(encoding="utf-8"))
e = c["entries"][0]
assert e["optional"] is False and e["reference_text_path"].endswith("reference.txt")
assert args[args.index("--runs")+1] == "3"
m = {"id":"probe", "family":e["family"], "quant":e["quant"], "elapsed_ms":12,
     "rtf":0.2, "load_ms":3, "compute_ms":9, "peak_rss_bytes":100,
     "wer":0.1, "text_chars":2, "segment_count":1, "transcription_text":"你好"}
print("noise", flush=True)
sys.stdout.buffer.write(("__OASR_BENCH_ENTRY__ " + json.dumps({"schema_version":1, "metrics":m}, ensure_ascii=False)+'\\n').encode('utf-8'))
''')
        self.assertEqual(output['output_sha256'], hashlib.sha256('你好'.encode('utf-8')).hexdigest())
        self.assertEqual(output['metrics']['load_ms'], 3)
        self.assertEqual(output['metrics']['wer'], 0.1)
        self.assertEqual(output['requested_backend'], 'cpu')
        self.assertNotIn('backend', output['metrics'])
        self.assertFalse((self.root / 'real').exists())

    def test_missing_pack_fails(self):
        self.pack.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke('raise AssertionError')

    def test_skipped_and_invalid_envelopes_fail(self):
        for payload in (None, {'schema_version': 1, 'metrics': None}, {'schema_version': 2, 'metrics': {}}):
            with self.assertRaises(ValueError):
                self.invoke(f'print("__OASR_BENCH_ENTRY__ ", {json.dumps(payload)!r})')

    def test_child_failure_and_no_envelope_fail(self):
        with self.assertRaises(RuntimeError):
            self.invoke('raise SystemExit(4)')
        with self.assertRaises(ValueError):
            self.invoke('print("no-envelope")')


if __name__ == '__main__':
    unittest.main()
