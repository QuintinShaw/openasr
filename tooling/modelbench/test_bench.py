import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench
import timings


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / 'plan.json'
        self.data = {'conditions': {'device': 'test'}, 'model': 'fixture',
                     'metrics': ['rtf', 'throughput'], 'higher_is_better': ['throughput'], 'jobs': []}
        for key in ('base', 'test', 'receipt'):
            self.data['jobs'].append({'id': key, 'inputs': [key],
                'argv': [sys.executable, '-c', f'print(open("{key}").read())']})
        self.data['jobs'][1].update(peers=['base'], exact_output=True)
        self.data['jobs'][2].update(check='Private delivery')
        self.write('base', rtf=2, throughput=1)
        self.write('test', rtf=1, throughput=3)
        (self.root/'receipt').write_text('{"passed":true}')

    def write(self, key, digest='a', **values):
        (self.root/key).write_text(json.dumps({'metrics': values, 'output_sha256': digest*64}))

    def cli(self, action, *args, expected=0):
        self.plan.write_text(json.dumps(self.data))
        result = subprocess.run([sys.executable, str(Path(bench.__file__)), action, str(self.plan),
                                '--state', 'state', *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stdout

    def report(self):
        return json.loads(self.cli('summary', '--json'))

    def test_counts_resume_and_checks(self):
        self.data['conditions']['tolerance_rel'] = {'rtf': 0.03, 'throughput': 0.01}
        self.assertEqual(self.report()['coverage'], 0)
        self.assertFalse((self.root / 'state').exists())
        self.cli('run')
        self.assertEqual(self.report()['compared'], 1)
        self.assertEqual(self.report()['checks'], {'Private delivery': 'PASS'})
        self.assertFalse(self.report()['regressions'])
        self.write('test', 'b', rtf=3, throughput=0.5)
        self.assertEqual(self.report()['pending_retests'], ['test'])
        self.assertEqual(self.report()['valid'], 0)
        out = self.cli('run', '--resume')
        self.assertIn('base reused', out)
        self.assertIn('test completed', out)
        self.assertEqual(len(self.report()['regressions']), 2)
        self.assertEqual(len(self.report()['output_changes']), 1)
        self.data['expected'] = 81
        self.assertIn('1/81', self.cli('summary'))
        self.data['model'] = 'different'
        self.assertEqual(self.report()['compared'], 0)
        self.assertEqual(self.report()['checks']['Private delivery'], 'STALE')

    def test_noise_requires_predeclared_bounds(self):
        self.write('test', rtf=2.01, throughput=1)
        self.cli('run')
        self.assertEqual(len(self.report()['unjudged']), 1)
        self.assertFalse(self.report()['regressions'])
        self.data['conditions']['tolerance_rel'] = {'rtf': 0.01}
        self.assertEqual(self.report()['valid'], 0)
        self.cli('run', '--resume')
        self.assertFalse(self.report()['unjudged'] or self.report()['regressions'])
        self.data['conditions']['tolerance_rel'] = {'rtf': -1}
        self.cli('run', expected=2)

    def test_inclusive_decimal_tolerance_in_both_directions(self):
        self.data['conditions']['tolerance_rel'] = {'rtf': 0.01, 'throughput': 0.01}
        self.write('base', rtf=1, throughput=1)
        self.write('test', rtf=1.01, throughput=0.99)
        self.cli('run')
        self.assertEqual(self.report()['regressions'], [])
        self.write('test', rtf=1.010001, throughput=0.989999)
        self.cli('run', '--resume')
        self.assertEqual(len(self.report()['regressions']), 2)

    def test_invalid_evidence_never_reused(self):
        for text in ('{}', '{"metrics":{"rtf":1,"throughput":2}}',
                     '{"metrics":{"rtf":true},"output_sha256":"bad"}'):
            (self.root/'test').write_text(text)
            self.cli('run', '--resume', expected=1)
            self.assertNotIn('test reused', self.cli('run', '--resume', expected=1))
            self.assertEqual(self.report()['coverage'], 0)
        (self.root/'receipt').write_text('{"passed":false}')
        self.cli('run', '--id', 'receipt', expected=1)
        self.assertEqual(self.report()['checks']['Private delivery'], 'FAILED')

    def test_bad_peer_fails_before_execution(self):
        self.data['jobs'][1]['peers'] = ['misspelled']
        self.cli('run', expected=2)
        self.assertFalse((self.root / 'state').exists())

    def test_pr_snapshot_bound_to_clean_revision(self):
        self.plan.write_text(json.dumps({'headRefOid': 'abc', 'state': 'OPEN',
                                        'statusCheckRollup': [{'conclusion': 'SUCCESS'}]}))
        with patch('subprocess.check_output', side_effect=['abc', '', 'abc', ' M file', 'other']):
            self.assertEqual(bench.pr_snapshot('.', self.plan), {'CI': 'PASS', 'Merged': 'NO'})
            for _ in range(2):
                self.assertTrue(bench.pr_snapshot('.', self.plan)['CI'].startswith('UNKNOWN'))

    def test_numeric_stage_events_only(self):
        result = timings.stages(['[time] native_transcribe: stage=inference duration_ms=21.4',
          'openasr_qwen_decode_profile: stage=prefill_chunk total_us=1500',
          'openasr_qwen_decode_profile: stage=prefill_chunk total_us=500',
          'openasr_qwen_decode_profile: cache_position=4 layers=14 total_us=100 build_us=42',
          'unrelated line', 'x: stage=foo duration_ms=unknown'])
        self.assertEqual(result['openasr_qwen_decode_profile.prefill_chunk']['median_ms'], 1)
        self.assertEqual(result['openasr_qwen_decode_profile.token.build']['sum_ms'], .042)
        self.assertEqual(len(result), 4)


if __name__ == '__main__':
    unittest.main()
