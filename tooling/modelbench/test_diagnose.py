from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench
import diagnose
import perf_gate


def fast_report():
    return {'schema': 'openasr.modelbench.perf_gate.v1', 'gate_mode': 'fast', 'backend': 'cpu',
            'gate': {'verdict': 'BASELINE_OK'}, 'probes': {'candidate_sha256': 'a' * 64},
            'serial': {f'unpinned|t={b}|controlled': {
                'candidate': {'warm_median_ms': ms, 'sample_text': text,
                              'unique_raw_texts': 1, 'truncated_max': 0}}
                for b, ms, text in [(0, 120, 'same'), (1, 100, 'same'), (2, 105, 'same'),
                                    (4, 80, 'different'), (8, 115, 'same')]}}


class DiagnoseTests(unittest.TestCase):
    def test_amdahl_treats_nested_stages_independently(self):
        timings = {'parent': {'median_ms': 80}, 'child': {'median_ms': 60}, 'all': 100}
        stages = diagnose.amdahl(timings, 100, timings)['stages']
        self.assertEqual(stages['parent']['upper_bound_speedup_x'], 5)
        self.assertEqual(stages['child']['upper_bound_speedup_x'], 2.5)
        self.assertIsNone(stages['all']['upper_bound_speedup_x'])
        for invalid in (101, -1, True, float('nan')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                diagnose.amdahl({'stage': invalid}, 100, ['stage'])

    def test_race_keeps_default_and_near_ties_but_not_changed_output(self):
        budgets = diagnose.enumerate_budgets('1,2,4,8,4')
        self.assertEqual(budgets, [0, 1, 2, 4, 8])
        result = diagnose.prune(fast_report(), budgets, 5)
        self.assertEqual(result['fastest_observed_budget'], 1)
        self.assertEqual(result['retained_budgets'], [1, 2, 0])
        self.assertEqual(result['output_changed_budgets'], [4])
        with self.assertRaises(ValueError):
            diagnose.enumerate_budgets('1,2,3,4,5,6,7,8')
        with self.assertRaises(ValueError):
            diagnose.prune(fast_report(), [0, 12], 5)
        with self.assertRaises(ValueError):
            diagnose.prune({**fast_report(), 'gate_mode': 'ship'}, budgets, 5)
        with self.assertRaises(ValueError):
            diagnose.prune({**fast_report(), 'backend': 'accelerated'}, budgets, 5)

    def test_cli_wisdom_hits_only_the_same_device_graph_and_build(self):
        def call(*argv):
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(bench.main(['diagnose', 'race', *argv]), 0)
            return json.loads(out.getvalue())

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            receipt = path / 'fast.json'
            receipt.write_text(json.dumps(fast_report()), encoding='utf-8')
            common = ['--wisdom', str(path / 'wisdom.json'), '--device', 'cpu', '--graph-signature', 'g1']
            args = [*common, '--build-fingerprint', 'a' * 64]
            plan = call(*args)
            self.assertEqual(plan['perf_gate_fast_args'][:2], ['--backend', 'cpu'])
            self.assertIn('0,1,2,4', plan['perf_gate_fast_args'])
            self.assertIsNone(plan['cached_hint'])
            self.assertEqual(call(*args, '--report', str(receipt))['retained_budgets'], [1, 2, 0])
            self.assertEqual(call(*args)['cached_hint'], [1, 2, 0])
            self.assertIsNone(call(*common, '--build-fingerprint', 'b' * 64)['cached_hint'])


class HostEnvironmentTests(unittest.TestCase):
    def test_host_environment_normalizes_first_gcc_line(self):
        with (patch.object(perf_gate.platform, 'freedesktop_os_release', return_value={'PRETTY_NAME': 'Debian 13'}),
              patch.object(perf_gate.platform, 'release', return_value='6.12'),
              patch.object(perf_gate.os, 'confstr', return_value='glibc 2.41', create=True),
              patch.object(perf_gate.subprocess, 'check_output', return_value='gcc 14.2\nCopyright')):
            self.assertEqual(perf_gate.host_environment(), {
                'os_pretty_name': 'Debian 13', 'kernel': '6.12', 'glibc': 'glibc 2.41', 'gcc': 'gcc 14.2',
            })

    def test_missing_host_tools_do_not_change_gate_verdict(self):
        args = perf_gate.build_parser().parse_args([
            'fast', '--probe', 'c', '--model', 'test', '--pack', 'p.oasr', '--wav', 'clip.wav',
        ])
        with (patch.object(perf_gate, '_run_gate_measurements', return_value={
                  'gate_mode': 'fast', 'mode': 'baseline_only', 'model': 'test',
                  'serial': {}, 'cancel': {}, 'concurrent': {},
              }),
              patch.object(perf_gate.platform, 'freedesktop_os_release', side_effect=OSError),
              patch.object(perf_gate.os, 'confstr', side_effect=AttributeError, create=True),
              patch.object(perf_gate.subprocess, 'check_output', side_effect=subprocess.TimeoutExpired('gcc', 2))):
            report = perf_gate.execute_gate(args)
        self.assertEqual(report['gate']['verdict'], 'BASELINE_OK')
        self.assertIsNone(report['host_env']['gcc'])
        lines = [line for line in perf_gate.format_summary(report).splitlines() if '[host_env]' in line]
        self.assertEqual(len(lines), 1)
        self.assertIn('os_pretty_name=unknown', lines[0])
        self.assertIn('glibc=unknown; gcc=unknown', lines[0])
