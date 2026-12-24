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

    def test_core_stage_formats_and_units(self):
        result = timings.stages([
            '[2026-01-02T03:04:05.123Z +6ms] native_transcribe: stage=inference duration_ms=56.789',
            'model_pack_load: pack_content_id=PRIVATE duration_ms=2.500 admitted_requested_bytes=42',
            'openasr cohere prepared-runtime: stage=weights elapsed_ms=1.50',
            'openasr cohere timing: stage=prepared_runtime elapsed_ms=2.10',
            'openasr cohere timing: stage=decoder elapsed_ms=2.00 generated_tokens=4 text_len=21',
            'openasr cohere timing: stage=decoder elapsed_ms=4.50 generated_tokens=7 text_len=30',
            'OPENASR_FIRERED_LLM_PROFILE stage=adapter ms=3.25',
            'openasr_xasr_profile stage=encoder_graph_compute elapsed_ms=0.123 frames=32 output_frames=8',
            'openasr_qwen_encoder_profile: rows=8 setup_us=0 compute_us=1234',
            'openasr_qwen_decode_profile: stage=prefill_chunk position_offset=0 chunk_len=4 total_us=600',
            'openasr_qwen_decode_profile: cache_position=4 layers=14 total_us=100 build_us=42 compute_us=58',
        ])
        self.assertEqual({key: v['sum_ms'] for key, v in result.items()}, {
            'native_transcribe.inference': 56.789, 'model_pack_load.load': 2.5,
            'openasr_cohere_prepared_runtime.weights': 1.5, 'openasr_cohere_timing.prepared_runtime': 2.1,
            'openasr_cohere_timing.decoder': 6.5, 'openasr_firered_llm_profile.adapter': 3.25,
            'openasr_xasr_profile.encoder_graph_compute': .123,
            'openasr_qwen_encoder_profile.setup': 0, 'openasr_qwen_encoder_profile.compute': 1.234,
            'openasr_qwen_decode_profile.prefill_chunk': .6, 'openasr_qwen_decode_profile.token': .1,
            'openasr_qwen_decode_profile.token.build': .042, 'openasr_qwen_decode_profile.token.compute': .058,
        })
        self.assertEqual(result['openasr_cohere_timing.decoder'], {'samples': 2, 'median_ms': 3.25, 'sum_ms': 6.5})

    def test_offline_whisper_graph_details_only(self):
        log = self.root / 'trace.log'
        rows = [
            'stage=encoder_graph event=detail status=ok upload_count=4 upload_bytes=200 graph_build_ms=2 '
            'upload_ms=3 buffer_alloc_ms=1 tensor_set_ms=2 compute_ms=40 total_ms=46',
            'stage=decoder_graph event=detail status=ok token_label=PRIVATE token_count=8 upload_count=2 '
            'upload_bytes=100 cross_cache_misses=0 graph_build_ms=0 upload_ms=1 compute_ms=7 total_ms=9',
            'stage=greedy_decode event=token status=ok step_index=1 token_id=123 is_eot=0',
            'stage=decoder_graph event=topk status=ok topk=123:0.5 total_ms=99',
            'stage=decoder_graph event=token status=ok token_id=123 total_ms=99',
            'stage=decoder_graph event=detail status=failed total_ms=99',
            'stage=decoder_persistent_cache event=detail status=ok total_ms=99',
            'stage=encoder_graph event=detail status=ok total_ms=10 total_ms=20',
            'stage=encoder_graph event=detail status=ok compute_ms=NaN upload_ms=-1 total_us=100',
        ]
        log.write_text(''.join(f'openasr_whisper_ggml_trace {row}\n' for row in rows))
        output = subprocess.check_output([sys.executable, bench.__file__, 'profile', log], text=True)
        expected = {}
        for graph, durations in [('encoder_graph', (2, 3, 40, 46)), ('decoder_graph', (0, 1, 7, 9))]:
            for phase, ms in zip(('graph_build', 'upload', 'compute', 'total'), durations):
                expected[f'openasr_whisper_ggml_trace.{graph}.{phase}'] = {'samples': 1, 'median_ms': ms, 'sum_ms': ms}
        self.assertEqual(json.loads(output), {'log': str(log), 'stages': expected})

    def test_stage_counters_reject_unrecognized_or_ambiguous_input(self):
        lines = [
            'PRIVATE: stage=secret duration_ms=8', 'native_transcribe: stage=secret duration_ms=8',
            'noise ] native_transcribe: stage=inference duration_ms=8',
            'openasr cohere decoded text: stage=decoder elapsed_ms=8',
            'openasr cohere timing: stage=secret elapsed_ms=8',
            'openasr cohere timing: stage=encoder elapsed_ms=1 elapsed_ms=2',
            'openasr cohere timing: stage=encoder duration_ms=8',
            'OPENASR_FIRERED_LLM_PROFILE decoder_backend=metal native_gqa=true',
            'OPENASR_FIRERED_LLM_PROFILE stage=adapter elapsed_ms=8',
            'openasr_xasr_profile stage=fbank ms=8',
            'openasr_qwen_decode_profile: stage=secret total_us=8',
            'openasr_qwen_decode_profile: stage=secret cache_position=4 total_us=8',
            'openasr_qwen_decode_profile: stage=greedy_decode_loop duration_ms=8',
            'openasr_qwen_encoder_profile: rows=8 setup_us=unknown compute_us=0.001',
            'openasr_qwen_encoder_profile: rows=8 stage=secret compute_us=20',
            'model_pack_load: message=PRIVATE duration_ms=8',
        ]
        lines.extend('openasr cohere timing: stage=decoder elapsed_ms=' + value
                     for value in ('', 'unknown', '-1', 'NaN', 'inf', '5ms', '1.2.3', '9' * 400))
        self.assertEqual(timings.stages(lines), {})
        self.assertEqual(timings.stages(['native_transcribe: stage=inference duration_ms=2 total_us=2000']),
                         {'native_transcribe.inference': {'samples': 1, 'median_ms': 2, 'sum_ms': 2}})


if __name__ == '__main__':
    unittest.main()
