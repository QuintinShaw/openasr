"""Offline CLI integration tests for portable coverage snapshots."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import scenario_matrix


BENCH = Path(__file__).with_name('bench.py').resolve()


class MatrixSnapshotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / 'plan.json'
        self.data = {'model': 'fixture', 'conditions': {'device': 'synthetic'}, 'jobs': [
            {'id': 'candidate', 'inputs': ['input'], 'argv': [sys.executable, '-c',
                'print(open("input").read())']}]}
        (self.root / 'input').write_text('{"metrics":{"rtf":1}}')
        self.save()

    def save(self):
        self.plan.write_text(json.dumps(self.data))

    def cli(self, *args, expected=0):
        result = subprocess.run([sys.executable, '-B', str(BENCH), *map(str, args)],
                                cwd=self.root, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result.stdout

    def snapshot(self):
        self.cli('run', self.plan, '--state', 'state')
        self.data['matrix'] = {'target': 'rc1', 'cases': {'candidate': 'linux/cpu/q4/short'}}
        self.save()
        summary = self.cli('summary', self.plan, '--state', 'state', '--json')
        self.assertEqual(json.loads(summary)['valid'], 1)
        dest = self.root / 'offline'
        dest.mkdir()
        shutil.copy(self.plan, dest / 'plan.json')
        shutil.copytree(self.root / 'state', dest / 'state')
        (dest / 'summary.json').write_text(summary)
        return dest

    def coverage(self, dest, expected=1, *extra):
        result = self.cli('coverage', '--snapshot', dest / 'plan.json', dest / 'summary.json',
                          'state', '--lane', 'linux/cpu', *extra, '--json', expected=expected)
        return json.loads(result) if expected != 2 else None

    def test_legacy_plan_migration_and_offline_snapshot(self):
        dest = self.snapshot()
        self.assertFalse((dest / 'input').exists())
        plan = json.loads(self.cli('coverage', '--plan', dest / 'plan.json',
                                   '--lane', 'linux/cpu', '--json', expected=1))
        report = self.coverage(dest)
        for actual, valid in ((plan, None), (report, 1)):
            self.assertEqual((actual['expected'], actual['covered'], actual['valid']), (9, 1, valid))
            self.assertEqual(len(actual['missing']), 8)
            for key in ('duplicates', 'invalid', 'missing_peers'):
                self.assertEqual(actual[key], [])

    def test_lanes_match_publication_contract(self):
        scripts = BENCH.parents[1] / 'publish-model' / 'scripts'
        if not (scripts / 'qualification.py').is_file():
            self.skipTest('standalone Modelbench copy')
        required = subprocess.check_output([sys.executable, '-B', '-c',
            'import qualification; print(*sorted(qualification.REQUIRED))'], cwd=scripts, text=True)
        self.assertEqual(required.split(), sorted(scenario_matrix.LANES))

    def test_full_matrix_and_lane_snapshots(self):
        # Job IDs alone suffice; references and checks do not create cases.
        self.data['matrix'] = {'target': 'rc1'}
        self.data['jobs'] = [dict(self.data['jobs'][0], id=case)
                             for case in sorted(scenario_matrix.CASES)]
        self.save()
        report = json.loads(self.cli('coverage', '--plan', self.plan, '--json'))
        self.assertEqual((report['expected'], report['covered'], report['valid']), (81, 81, None))
        self.assertFalse((self.root / 'state').exists())
        sources = []
        for lane in ('linux/cpu', 'macos/metal'):
            plan = self.root / (lane.split('/')[0] + '.json')
            jobs = [j for j in self.data['jobs'] if j['id'].startswith(lane + '/')]
            jobs += [dict(jobs[0], id='check', check='Implementation',
                          argv=[sys.executable, '-c', 'print(\'{"passed":true}\')'])]
            plan.write_text(json.dumps(dict(self.data, jobs=jobs)))
            self.cli('run', plan, '--state', lane)
            snapshot = plan.with_suffix('.summary')
            snapshot.write_text(self.cli('summary', plan, '--state', lane, '--json'))
            sources.extend(['--snapshot', plan, snapshot, lane, '--lane', lane])
        report = json.loads(self.cli('coverage', *sources, '--json'))
        self.assertEqual((report['expected'], report['valid']), (18, 18))
        self.assertEqual(report['qualification'], 'not_assessed')
        self.assertEqual(len(report['unpaired']), 18)
        self.assertIn('EVIDENCE COVERED', self.cli('coverage', *sources))

    def test_duplicate_cannot_replace_a_missing_scenario(self):
        cases = sorted(scenario_matrix.CASES)
        mapping = dict(enumerate(cases))
        mapping[0] = cases[1]
        self.data['matrix'] = {'target': 'rc1', 'cases': mapping}
        self.data['jobs'] = [dict(self.data['jobs'][0], id=str(i)) for i in mapping]
        self.save()
        report = json.loads(self.cli('coverage', '--plan', self.plan, '--json', expected=1))
        self.assertEqual(report['covered'], 80)
        self.assertEqual(report['missing'], [cases[0]])
        self.assertEqual(report['duplicates'], [cases[1]])

    def test_bad_cases_rejected_before_running_anything(self):
        for cases in [{}, {'other': 'linux/cpu/q4/short'}, {'candidate': 'macos/cuda/q4/batch'},
                      {'candidate': 'linux/cpu/q4/warm'}]:
            self.data['matrix'] = {'target': 'rc1', 'cases': cases}
            self.save()
            self.cli('coverage', '--plan', self.plan, expected=2)
        self.data['conditions']['backend'] = 'metal'
        self.data['matrix']['cases']['candidate'] = 'linux/cpu/q4/short'
        self.save()
        self.cli('coverage', '--plan', self.plan, expected=2)
        self.assertFalse((self.root / 'state').exists())

    def test_corrupt_snapshot_log(self):
        dest = self.snapshot()
        job = hashlib.sha256(b'candidate').hexdigest()
        (dest / 'state' / job / 'stdout').write_text('damaged')
        report = self.coverage(dest)
        self.assertEqual(report['valid'], 0)
        self.assertTrue(report['invalid'])

    def test_declared_peer_must_remain_valid(self):
        self.data['jobs'].append({'id': 'reference', 'inputs': ['input'],
                                  'argv': self.data['jobs'][0]['argv']})
        self.data['jobs'][0]['peers'] = ['reference']
        self.save()
        dest = self.snapshot()
        peer = hashlib.sha256(b'reference').hexdigest()
        (dest / 'state' / peer / 'stdout').write_text('damaged')
        report = self.coverage(dest)
        self.assertEqual(report['valid'], 1)  # The candidate is intact, not its comparison.
        self.assertEqual(report['missing_peers'], ['linux/cpu/q4/short: reference'])

    def test_invalid_summary_options_rejected_at_planning(self):
        self.data['matrix'] = {'target': 'rc1', 'cases': {'candidate': 'linux/cpu/q4/short'}}
        for key, value in [('expected', 0), ('higher_is_better', ['not_a_metric'])]:
            self.data[key] = value
            self.save()
            self.cli('coverage', '--plan', self.plan, expected=2)
            del self.data[key]

    def test_old_record_not_counted_after_input_change(self):
        self.snapshot()
        (self.root / 'input').write_text('{"metrics":{"rtf":2}}')
        summary = self.cli('summary', self.plan, '--state', 'state', '--json')
        self.assertEqual(json.loads(summary)['coverage'], 1)
        (self.root / 'summary.json').write_text(summary)
        self.assertEqual(self.coverage(self.root)['valid'], 0)

    def test_rerun_cannot_back_a_different_case(self):
        first = self.snapshot()
        self.data['matrix']['cases']['candidate'] = 'linux/cpu/q4/long'
        self.save()
        self.cli('run', self.plan, '--state', 'state')
        summary = self.cli('summary', self.plan, '--state', 'state', '--json')
        (self.root / 'summary.json').write_text(summary)
        report = self.coverage(first, 1, '--snapshot', self.plan, self.root / 'summary.json', 'state')
        self.assertEqual((report['covered'], report['valid'], len(report['invalid'])), (2, 0, 2))

    def test_snapshot_plan_mismatch(self):
        dest = self.snapshot()
        plan = json.loads((dest / 'plan.json').read_text())
        plan['model'] = 'other'
        (dest / 'plan.json').write_text(json.dumps(plan))
        self.coverage(dest, 2)

    def test_snapshots_with_different_targets_rejected(self):
        first = self.snapshot()
        self.data['matrix']['target'] = 'rc2'
        self.save()
        summary = self.cli('summary', self.plan, '--state', 'state', '--json')
        second = self.root / 'second'
        second.mkdir()
        shutil.copy(self.plan, second / 'plan.json')
        shutil.copytree(self.root / 'state', second / 'state')
        (second / 'summary.json').write_text(summary)
        self.coverage(first, 2, '--snapshot', second / 'plan.json', second / 'summary.json', 'state')


if __name__ == '__main__':
    unittest.main()
