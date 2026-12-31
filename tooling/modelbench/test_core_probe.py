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
import json, os, pathlib, sys
args = sys.argv[1:]
assert args[0] == "bench-entry"
flags = dict(zip(args[1::2], args[2::2]))
assert (flags["--id"], flags["--family"], flags["--quant"], flags["--runs"]) == ("probe", "f😀", "q", "3")
assert os.environ["OPENASR_HOME"] != os.environ.get("REAL_HOME")
assert pathlib.Path(os.environ["OPENASR_HOME"]).is_dir()
assert os.environ["OPENASR_GGML_BACKEND"] == "cpu"
assert pathlib.Path(args[args.index("--pack")+1]).is_file()
assert pathlib.Path(args[args.index("--audio")+1]).is_file()
assert args[args.index("--reference")+1].endswith("reference.txt")
assert args[args.index("--runs")+1] == "3"
m = {"id":"probe", "family":flags["--family"], "quant":flags["--quant"], "elapsed_ms":12,
     "rtf":0.2, "load_ms":3, "compute_ms":9, "peak_rss_bytes":100,
     "wer":0.1, "text_chars":2, "segment_count":1, "transcription_text":"你好"}
print("noise", flush=True)
sys.stdout.buffer.write(("__OASR_BENCH_ENTRY__ " + json.dumps({"schema_version":2, "metrics":m}, ensure_ascii=False)+'\\n').encode('utf-8'))
''')
        self.assertEqual(output['output_sha256'], hashlib.sha256('你好'.encode('utf-8')).hexdigest())
        self.assertEqual(output['metrics']['load_ms'], 3)
        self.assertEqual(output['metrics']['wer'], 0.1)
        self.assertEqual(output['requested_backend'], 'cpu')
        self.assertNotIn('backend', output['metrics'])
        self.assertFalse((self.root / 'real').exists())

    def test_profile_is_opt_in_even_with_inherited_diagnostics(self):
        timers = ('OPENASR_TIMING', 'OPENASR_QWEN_ENCODER_PROFILE', 'OPENASR_QWEN_DECODE_PROFILE',
                  'OPENASR_COHERE_DEBUG_TIMINGS', 'OPENASR_FIRERED_LLM_PROFILE')
        other = ('OPENASR_COHERE_DEBUG_TOKENS', 'OPENASR_COHERE_DEBUG_ENCODER',
                 'OPENASR_COHERE_DEBUG_ENCODER_BUILD', 'OPENASR_COHERE_DEBUG_CONV_DIMS',
                 'OPENASR_COHERE_DEBUG_BN_FOLD', 'OPENASR_QWEN_PREFILL_ALLOCATION_PROFILE',
                 'OPENASR_MOSS_TD_PROFILE', 'OPENASR_SEQ2SEQ_TRACE_FILE', 'OPENASR_SEQ2SEQ_TRACE_MODE',
                 'OPENASR_SEQ2SEQ_TRACE_PROVIDER', 'OPENASR_SEQ2SEQ_TRACE_DEVICE', 'OPENASR_WHISPER_GGML_TRACE',
                 'OPENASR_WHISPER_GGML_TRACE_TOPK', 'OPENASR_WHISPER_GGML_TRACE_PRELUDE',
                 'OPENASR_WHISPER_GGML_TRACE_ENCODER', 'OPENASR_WHISPER_GGML_TRACE_ENCODER_LAYER0',
                 'OPENASR_WHISPER_MEL_TRACE', 'OPENASR_XASR_PROFILE')
        inherited = dict.fromkeys(timers + other + ('OPENASR_LOG_GGML_BACKEND_INIT',
                    'OPENASR_LOG_GGML_CONTEXTS', 'OPENASR_RECEIPT_MEMORY_NOTES',
                    'OPENASR_DIARIZE_DEBUG', 'OPENASR_COHERE_DEBUG_FUTURE'), '0')
        inherited['OPENASR_DIAGNOSTICS'] = 'tokens,tensors,graph'
        with patch.dict(os.environ, inherited):
            for enabled in (False, True):
                with self.subTest(profile=enabled):
                    self.args.profile = enabled
                    output = self.invoke(f'''
import json, os, sys
assert os.environ.get('OPENASR_DIAGNOSTICS') == {('timing' if enabled else None)!r}
assert not any(k in os.environ for k in {timers + other!r})
assert not any(k in os.environ for k in ('OPENASR_LOG_GGML_BACKEND_INIT', 'OPENASR_LOG_GGML_CONTEXTS', 'OPENASR_RECEIPT_MEMORY_NOTES', 'OPENASR_DIARIZE_DEBUG', 'OPENASR_COHERE_DEBUG_FUTURE'))
print('openasr cohere timing: stage=encoder elapsed_ms=12.34 frames=50 hidden=8', file=sys.stderr)
print('openasr cohere decoded text: PRIVATE', file=sys.stderr)
m = dict(id='probe', family={self.args.family!r}, quant='q', elapsed_ms=50, transcription_text='PRIVATE')
print('__OASR_BENCH_ENTRY__', json.dumps(dict(schema_version=2, metrics=m)))
''')
                    self.assertNotIn('PRIVATE', json.dumps(output))
                    if enabled:
                        self.assertEqual(output['stages'], {'openasr_cohere_timing.encoder':
                                         {'samples': 1, 'median_ms': 12.34, 'sum_ms': 12.34}})
                    else:
                        self.assertNotIn('stages', output)

    def test_missing_pack_fails(self):
        self.pack.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke('raise AssertionError')

    def test_skipped_and_invalid_envelopes_fail(self):
        for payload in (None, {'schema_version': 1, 'metrics': None}, {'schema_version': 2, 'metrics': {}}):
            with self.assertRaises(ValueError):
                self.invoke(f'print("__OASR_BENCH_ENTRY__ ", {json.dumps(payload)!r})')

    def test_child_failure_and_no_envelope_fail(self):
        with self.assertRaisesRegex(RuntimeError, '^bench-entry exited 4$'):
            self.invoke('import sys; print("PRIVATE", file=sys.stderr); raise SystemExit(4)')
        with self.assertRaises(ValueError):
            self.invoke('print("no-envelope")')


if __name__ == '__main__':
    unittest.main()
