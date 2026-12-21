"""Isolated CLI tests, including a local binary transport stand-in."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


CLI = [sys.executable, str(Path(__file__).with_name('stage.py').resolve())]


class StageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'in'
        self.dest = self.root / 'out'
        self.target = ['--to', 'out', '--cache', 'cache']
        self.send = ['send', 'in', '--block', '512']

    def cli(self, *args, fail=False, data=None):
        p = subprocess.run([*CLI, *args], cwd=self.root, input=data, capture_output=True, timeout=10)
        self.assertEqual(p.returncode, int(fail), p.stderr)
        return p.stderr if fail else json.loads(p.stdout)

    def test_build_key_and_failure(self):
        self.source.write_bytes(b'one')
        command = ['--', sys.executable, '-c',
                   'from pathlib import Path; import os; '
                   'Path(os.environ["STAGE_OUTPUT"]).write_bytes(Path("in").read_bytes()); '
                   'assert not Path("fail").exists()']
        build = ['build', '--cache', 'cache', '--input', 'in', '--output', 'out', '--condition']
        first = self.cli(*build, 'cpu', *command)
        self.assertFalse(first['hit'])
        self.dest.write_bytes(b'broken')
        self.assertTrue(self.cli(*build, 'cpu', *command)['hit'])
        self.assertEqual(self.dest.read_bytes(), b'one')
        artifact = self.root / 'cache' / 'builds' / first['key']
        artifact.write_bytes(b'bad')
        self.assertFalse(self.cli(*build, 'cpu', *command)['hit'])
        self.assertFalse(self.cli(*build, 'gpu', *command)['hit'])
        self.source.write_bytes(b'two')
        marker = self.root / 'fail'
        marker.touch()
        self.cli(*build, 'gpu', *command, fail=True)
        self.assertEqual(self.dest.read_bytes(), b'one')
        marker.unlink()
        self.assertFalse(self.cli(*build, 'gpu', *command)['hit'])
        self.assertEqual(self.dest.read_bytes(), b'two')

    def test_delta_and_corrupt_cache(self):
        self.source.write_bytes(b'a'*512 + b'b'*512 + b'c')
        self.dest.write_bytes(b'a'*512 + b'd'*512 + b'c-more')
        via = ['--via', *CLI, 'receive', *self.target]
        self.assertEqual(self.cli(*self.send, *via)['sent'], 512)
        self.assertEqual(self.source.read_bytes(), self.dest.read_bytes())
        self.assertEqual(self.cli(*self.send, *self.target)['sent'], 0)
        self.dest.write_bytes(b'')
        for cached in (self.root / 'cache/chunks').iterdir():
            cached.write_bytes(b'x' * cached.stat().st_size)
        self.assertEqual(self.cli(*self.send, *self.target)['sent'], 1025)
        self.assertEqual(self.dest.read_bytes(), self.source.read_bytes())

    def test_resume_and_integrity(self):
        a, b = b'a'*512, b'b'*512
        def sha(x):
            return hashlib.sha256(x).digest()

        self.source.write_bytes(a + b)
        self.dest.write_bytes(b'old')
        cases = [(sha(a+b), a+b[:30], 512), (sha(a+b), a+a, 512), (sha(a), a+b, 0)]
        for i, (expected, payload, remaining) in enumerate(cases):
            target = ['--to', 'out', '--cache', f'cache{i}']
            header = struct.pack('!4sQI?32s', b'STG1', 1024, 512, False, expected)
            self.cli('receive', *target, data=header+sha(a)+sha(b)+payload, fail=True)
            self.assertEqual(self.dest.read_bytes(), b'old')
            self.assertEqual(self.cli(*self.send, *target)['sent'], remaining)
            self.assertEqual(self.dest.read_bytes(), a+b)
            self.dest.write_bytes(b'old')

    def test_empty_and_multiple_batches(self):
        for data in (b'', b'01234567' * (1 << 20) + b'end'):
            self.source.write_bytes(data)
            result = self.cli('send', 'in', '--block', '1100000', *self.target)
            self.assertEqual(result['sha256'], hashlib.sha256(data).hexdigest())
            self.assertEqual(self.dest.read_bytes(), data)

    def test_slow_payload_and_blocked_write(self):
        self.source.write_bytes(bytes(range(256)) * 4096)
        receiver = r'''
import sys, time
src = sys.stdin.buffer
src.read(49 + 32)
sys.stdout.buffer.write(b'\x01')
sys.stdout.buffer.flush()
for _ in range(256):
    src.read(4096)
    time.sleep(0.02)
'''
        err = self.cli('send', 'in', '--min-rate', '10000000', '--grace', '0.15',
                       '--idle', '2', '--via', sys.executable, '-c', receiver, fail=True)
        self.assertIn(b'B/s below --min-rate', err)
        stalled = receiver.split('for _')[0] + 'time.sleep(30)'
        err = self.cli('send', 'in', '--idle', '0.3', '--via', sys.executable,
                       '-c', stalled, fail=True)
        self.assertIn(b'limit exceeded', err)

    def test_rate_excludes_cache_negotiation_and_confirmation(self):
        self.source.write_bytes(bytes(range(256)) * 2)
        limits = ['--min-rate', '1e12', '--grace', '0.05']
        receiver = r'''
import sys, time
src, reply = sys.stdin.buffer, sys.stdout.buffer
header = src.read(49)
src.read(32)
time.sleep(0.1)
reply.write(b'\x01')
reply.flush()
src.read(512)
time.sleep(0.1)
reply.write(header[-32:])
'''
        self.assertEqual(self.cli(*self.send, *limits, '--via', sys.executable,
                                  '-c', receiver)['sent'], 512)
        self.cli(*self.send, *self.target)
        self.assertEqual(self.dest.read_bytes(), self.source.read_bytes())
        self.assertEqual(self.cli(*self.send, '--min-rate', '1e12', '--grace', '1e-9',
                                  *self.target)['sent'], 0)
        for flag, value in [('--min-rate', '-1'), ('--min-rate', 'nan'), ('--grace', '0')]:
            self.assertIn(flag.encode(), self.cli(*self.send, flag, value, *self.target, fail=True))

    def test_separate_verification_budget(self):
        self.source.write_bytes(b'')
        args = ['send', 'in', '--idle', '0.25', '--verify-timeout']
        via = ['--via', sys.executable, '-c',
               'import sys,time; h=sys.stdin.buffer.read(49); time.sleep(.6); sys.stdout.buffer.write(h[-32:])']
        self.assertEqual(self.cli(*args, '2', *via)['size'], 0)
        self.assertIn(b'limit exceeded', self.cli(*args, '0.2', *via, fail=True))

    def test_timeout_and_pin(self):
        self.source.write_bytes(b'x')
        self.cli(*self.send, '--sha256', '00'*32, *self.target, fail=True)
        for limit in ('--idle', '--timeout'):
            err = self.cli(*self.send, limit, '0.2', '--via', sys.executable,
                           '-c', 'import time; time.sleep(30)', fail=True)
            self.assertIn(b'limit exceeded', err)
        self.assertFalse(self.dest.exists())


if __name__ == '__main__':
    unittest.main()
