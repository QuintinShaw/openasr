"""Offline performance triage. No probe execution or qualification decisions."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


RECIPES = (
    {'evidence': '#565', 'scope': 'Qwen direct discrete GPU',
     'trap': 'Streaming activation can prepare a split owner before steady-state decode.',
     'recipe': 'Verify warmup and decode share the unified weight binding, with fresh logical decode state.'},
    {'evidence': '#575', 'scope': 'Moonshine CPU attention',
     'trap': 'Reprojecting or copying visible attention state on every token adds avoidable work.',
     'recipe': 'Reuse visible self-attention rows and keep verified tied embeddings mapped; check token parity.'},
    {'evidence': '#600', 'scope': 'Moonshine Tiny offline Linux CPU',
     'trap': 'KV reuse alone does not eliminate per-token graph construction.',
     'recipe': 'Measure reusable step graphs separately, masking unwritten KV and preserving scheduler overrides.'},
    {'evidence': '#601', 'scope': 'Shared Conformer CPU encoder',
     'trap': 'Layout conversions and poorly vectorized temporal convolution can dominate a nominal kernel win.',
     'recipe': 'Measure end-to-end with channel-contiguous depthwise convolution and shared projection paths.'},
    {'evidence': '#616', 'scope': 'SessionPool',
     'trap': 'A pool can duplicate model residency or let canceled work poison the next request.',
     'recipe': 'Share sealed immutable weights; isolate mutable sessions and verify post-cancel baseline return.'},
    {'evidence': 'FOLLOWUPS.md', 'scope': 'Host toolchain and mixed-budget concurrency',
     'trap': 'Distro/toolchain shifts and lane queues can hide behind aggregate timing or RSS.',
     'recipe': 'Fingerprint the host and inspect per-lane tails, cancellation and same-scenario A/A noise.'},
)


def read_object(path):
    obj = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise ValueError(f'{path}: expected a JSON object')
    return obj


def milliseconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('expected finite nonnegative milliseconds')
    return value


def amdahl(timings, total_ms, stages, metric='median_ms'):
    if not isinstance(timings, dict):
        raise ValueError('expected a JSON object of per-stage timings')
    total_ms = milliseconds(total_ms)
    if total_ms == 0:
        raise ValueError('total_ms must be positive')
    bounds = {}
    for stage in stages:
        value = timings.get(stage)
        ms = milliseconds(value.get(metric) if isinstance(value, dict) else value)
        if ms > total_ms:
            raise ValueError(f'{stage}: duration exceeds same-scope total_ms')
        # Independent bound per stage; profile counters may overlap or be nested.
        bounds[stage] = {'ms': ms, 'fraction': ms / total_ms,
                         'upper_bound_speedup_x': total_ms / (total_ms - ms) if ms < total_ms else None}
    return {'total_ms': total_ms, 'stages': bounds}


def enumerate_budgets(raw):
    budgets = list(dict.fromkeys([0, *(int(value) for value in raw.split(','))]))
    if len(budgets) > 8 or min(budgets) < 0:
        raise ValueError('use at most eight nonnegative budgets including 0 (the default fallback)')
    return budgets


def prune(report, budgets, slack_pct):
    gate = report.get('gate')
    if (report.get('schema') != 'openasr.modelbench.perf_gate.v1' or report.get('gate_mode') != 'fast'
            or report.get('backend') != 'cpu'
            or not isinstance(gate, dict) or gate.get('verdict') not in ('BASELINE_OK', 'PASS')):
        raise ValueError('race requires a passing CPU perf-gate fast report')
    if not math.isfinite(slack_pct) or not 0 <= slack_pct <= 100:
        raise ValueError('slack_pct must be in [0, 100]')
    try:
        cells = {b: report['serial'][f'unpinned|t={b}|controlled']['candidate'] for b in budgets}
        default = cells[0]
        if default['unique_raw_texts'] != 1:
            raise ValueError('default budget transcript varied across repeats')
        valid = {b: milliseconds(c['warm_median_ms']) for b, c in cells.items()
                 if c['unique_raw_texts'] == 1 and c['sample_text'] == default['sample_text']
                 and c['truncated_max'] == default['truncated_max']}
    except (KeyError, TypeError) as exc:
        raise ValueError('missing unpinned controlled measurements or transcript evidence') from exc
    if any(ms == 0 for ms in valid.values()):
        raise ValueError('race needs positive warm timings; use a longer sample')
    ranked = sorted(valid, key=valid.get)
    fastest = ranked[0]
    cutoff = valid[fastest] * (1 + slack_pct / 100)
    return {'fastest_observed_budget': fastest, 'warm_median_ms': valid,
            'retained_budgets': [b for b in ranked if b == 0 or valid[b] <= cutoff],
            'output_changed_budgets': [b for b in budgets if b not in valid]}


def race(args):
    budgets = enumerate_budgets(args.budgets)
    identity = (args.device, args.graph_signature, args.build_fingerprint)
    if any(identity) or args.wisdom:
        if not args.wisdom or not all(identity):
            raise ValueError('wisdom requires --wisdom, --device, --graph-signature and --build-fingerprint together')
    key = json.dumps(identity, separators=(',', ':'))
    cache = read_object(args.wisdom) if args.wisdom and args.wisdom.exists() else {}
    result = {'budgets': budgets, 'cached_hint': cache.get(key),
              'perf_gate_fast_args': ['--backend', 'cpu', '--budgets', ','.join(map(str, budgets)), '--topologies', 'unpinned',
                                      '--control-modes', 'controlled', '--skip-cancel', '--skip-concurrent']}
    if args.report:
        report = read_object(args.report)
        probes = report.get('probes')
        if args.wisdom and (not isinstance(probes, dict) or probes.get('candidate_sha256') != args.build_fingerprint):
            raise ValueError('build fingerprint must match the report candidate probe SHA-256')
        result.update(prune(report, budgets, args.slack_pct))
        if args.wisdom:
            cache[key] = result['retained_budgets']
            with TemporaryDirectory(dir=args.wisdom.parent) as scratch:
                pending = Path(scratch) / 'wisdom.json'
                pending.write_text(json.dumps(cache, indent=2, allow_nan=False) + '\n', encoding='utf-8')
                pending.replace(args.wisdom)
    return result


def add_parser(commands):
    parser = commands.add_parser('diagnose', help='offline Amdahl bounds, verified recipes and fast-race triage')
    parser.set_defaults(func=show)
    sub = parser.add_subparsers(dest='diagnostic', required=True)
    sub.add_parser('recipes', help='list historical traps and recipes')
    p = sub.add_parser('amdahl', help='compute independent theoretical bounds from a single timing object')
    p.add_argument('timings', type=Path)
    p.add_argument('--total-ms', required=True, type=float, help='wall time over the same sample scope')
    p.add_argument('--stage', action='append', required=True, help='stage name (repeatable)')
    p.add_argument('--metric', choices=('median_ms', 'sum_ms'), default='median_ms')
    p = sub.add_parser('race', help='enumerate thread budgets or prune them from a perf-gate fast report')
    p.add_argument('--budgets', default='0,1,2,4', help='CSV; 0 is always retained as the fallback')
    p.add_argument('--report', type=Path, help='perf-gate fast JSON from the same short-sample race')
    p.add_argument('--slack-pct', type=float, default=5, help='keep output-matching budgets within this percent of fastest')
    p.add_argument('--wisdom', type=Path, help='local JSON cache in an existing directory')
    p.add_argument('--device')
    p.add_argument('--graph-signature')
    p.add_argument('--build-fingerprint', help='candidate probe SHA-256')


def show(args):
    if args.diagnostic == 'amdahl':
        timings = read_object(args.timings)
        result = amdahl(timings.get('stages', timings), args.total_ms, args.stage, args.metric)
    elif args.diagnostic == 'recipes':
        result = RECIPES
    else:
        result = race(args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
