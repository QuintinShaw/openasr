#!/usr/bin/env python3
"""Local model experiments. No network access unless explicitly using stage --via."""

import argparse
import hashlib
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import subprocess

import timings

import core_probe
import diagnose
import perf_gate
import runner
import stage


def quick(args):
    if args.runs < 1 or args.timeout < 1:
        raise ValueError('runs and timeout must be positive')
    jobs = []
    for name, binary in [('baseline', args.baseline), ('candidate', args.binary)]:
        if binary:
            job = core_probe.make_job(name, binary, args.family, args.quant, args.pack,
                                      args.audio, args.backend, args.runs, args.reference)
            if args.profile:
                job['argv'].append('--profile')
            job['timeout_s'] = args.timeout
            jobs.append(job)
    if args.baseline:
        jobs[-1].update(peers=['baseline'], exact_output=True)
    metrics = ['elapsed_ms', 'rtf']
    if args.runs > 1:
        metrics += ['compute_ms', 'load_ms']
    if args.reference:
        metrics.append('wer')
    plan = {'model': args.model, 'conditions': {'model': args.model, 'device': args.device, 'backend': args.backend,
            'quant': args.quant, 'runs': args.runs}, 'metrics': metrics, 'jobs': jobs}
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    with args.plan.open('x', encoding='utf-8') as output:
        json.dump(plan, output, indent=2, ensure_ascii=False)
    return 0


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def summarize(plan, rows):
    """One candidate per experiment; references do not inflate coverage."""
    checks = {row['job']['check']: ('PASS' if row['status'] == 'valid' else row['status'].upper())
              for row in rows if 'check' in row['job']}
    by_id = {row['job']['id']: row for row in rows if 'check' not in row['job']}
    references = {p for row in by_id.values() for p in row['job'].get('peers', [])}
    candidates = [key for key in by_id if key not in references]
    metrics, higher, expected = runner.summary_options(plan, len(candidates))
    tolerances = plan.get('conditions', {}).get('tolerance_rel', {})
    pending, gaps, changes, results, comparisons, unjudged = [], [], [], {}, [], []
    for key, row in by_id.items():
        if row['status'] != 'valid':
            pending.append(f"{key}: {row['status']}")
            continue
        data = row['result']
        values = data.get('metrics')
        if not isinstance(values, dict) or any(not number(values.get(m)) for m in metrics):
            pending.append(f'{key}: missing/invalid metrics; fix adapter and rerun')
            continue
        results[key] = values
    compared = 0
    for key in candidates:
        job = by_id[key]['job']
        if key not in results or not job.get('peers'):
            continue
        complete = True
        for peer in job['peers']:
            if peer not in results:
                complete = False
                continue
            if job.get('exact_output'):
                hashes = [by_id[i]['result'].get('output_sha256') for i in (key, peer)]
                if hashes[0] != hashes[1]:
                    changes.append(f'{key}/{peer}: output changed')
            for metric in metrics:
                new, old = results[key][metric], results[peer][metric]
                change = f'{(new / old - 1):+.2%}' if old else f'{new-old:+g} absolute'
                label = f'{key}/{peer} {metric}: {old:g} -> {new:g} ({change})'
                comparisons.append(label)
                if (new < old if metric in higher else new > old):
                    if metric not in tolerances:
                        unjudged.append(label)
                    else:
                        # Compare decimal inputs exactly at the inclusive tolerance boundary.
                        before, after, bound = map(lambda x: Fraction(str(x)), (old, new, tolerances[metric]))
                        if abs(after - before) > before * bound:
                            gaps.append(label)
        compared += int(complete)
    missing = expected - len(candidates)
    if missing:
        pending.append(f'define {missing} remaining experiment(s)')
    single = [k for k in candidates if not by_id[k]['job'].get('peers')]
    pending += [f'{k}: {v}' for k, v in checks.items() if v != 'PASS']
    issues = pending + changes + gaps
    follow = issues[0] if issues else ('add comparable references' if single else 'review results and qualification evidence')
    if unjudged and not issues:
        follow = 'review variation before concluding: ' + unjudged[0]
    return {'model': plan.get('model', 'Local plan'), 'expected': expected, 'checks': checks,
            'stages': {k: by_id[k]['result']['stages'] for k in results if by_id[k]['result'].get('stages')},
            'pending_retests': [k for k in by_id if by_id[k]['status'] in ('failed', 'stale')],
            'coverage': sum(k in results or by_id[k].get('previous_measurement', False) for k in candidates),
            'valid': sum(k in results for k in candidates), 'compared': compared,
            'pending': pending, 'output_changes': changes, 'regressions': gaps, 'unjudged': unjudged,
            'comparisons': comparisons, 'metrics': results,
            'job_seconds': round(sum(r['elapsed_s'] or 0 for r in rows), 2),
            'overall': 'INCOMPLETE' if issues or single else 'EXPERIMENT REVIEW', 'next': follow}


def profile(args):
    for path in args.logs:
        with path.open(encoding='utf-8', errors='replace') as stream:
            print(json.dumps({'log': str(path), 'stages': timings.stages(stream)}, allow_nan=False))
    return 0


def pr_snapshot(repo, path):
    """Only surface CI for a clean checkout matching the captured PR head."""
    def git(*args):
        return subprocess.check_output(['git', '-C', repo, *args], text=True, timeout=10).strip()
    pr = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(pr, dict) or git('rev-parse', 'HEAD') != pr.get('headRefOid') or git('status', '--porcelain'):
        return {'CI': 'UNKNOWN (checkout mismatch)', 'Merged': 'UNKNOWN'}
    checks = pr.get('statusCheckRollup') or []
    if not isinstance(checks, list) or not all(isinstance(c, dict) for c in checks):
        raise ValueError('invalid PR snapshot checks')
    states = [c.get('conclusion') or c.get('state') for c in checks]
    ci = 'UNKNOWN'
    if any(s in ('FAILURE', 'ERROR', 'CANCELLED', 'TIMED_OUT', 'ACTION_REQUIRED') for s in states):
        ci = 'FAIL'
    elif states and all(s == 'SUCCESS' for s in states):
        ci = 'PASS'
    elif states:
        ci = 'CHECK REQUIRED'
    return {'CI': ci, 'Merged': {'MERGED': 'YES', 'OPEN': 'NO', 'CLOSED': 'NO'}.get(pr.get('state'), 'UNKNOWN')}


def show(args):
    raw = args.plan.read_bytes()
    plan = json.loads(raw.decode('utf-8'))
    rows = runner.inspect_jobs(args.plan, args.state, raw=raw)
    report = summarize(plan, rows)
    if 'matrix' in plan and args.json:
        report['matrix_snapshot'] = {
            'plan_sha256': hashlib.sha256(raw).hexdigest(),
            'records': {r['job']['id']: r['record_sha256'] for r in rows if r['status'] == 'valid'},
        }
    if bool(args.repo) != bool(args.pr_json):
        raise ValueError('provide --repo and --pr-json together')
    if args.repo:
        report['pr_snapshot'] = pr_snapshot(args.repo, args.pr_json)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    print(report['model'])
    for label in ('Implementation', 'Quantization', 'Private delivery'):
        print(f"{label:21} {report['checks'].get(label, 'UNKNOWN')}")
    for label, key in [('Coverage', 'coverage'), ('Valid evidence', 'valid'), ('Comparison', 'compared')]:
        print(f"{label:21} {report[key]}/{report['expected']}")
    for label, key in [('Performance gaps', 'regressions'), ('Unrated differences', 'unjudged'), ('Output changes', 'output_changes'), ('Pending items', 'pending')]:
        print(f'{label:21} {len(report[key])}')
    print(f"Pending retests       {len(report['pending_retests'])}")
    for label, value in report.get('pr_snapshot', {'CI': 'UNKNOWN', 'Merged': 'UNKNOWN'}).items():
        print(f'{label + " (snapshot)":21} {value}')
    print(f"Recorded job time     {report['job_seconds']}s\nOverall               {report['overall']}")
    print('Next:', report['next'])
    if args.details:
        for key in ('pending', 'output_changes', 'comparisons'):
            for detail in report[key]:
                print(detail)
        for key, values in report['metrics'].items():
            print(key, json.dumps(values, sort_keys=True))
        for key, stages in report['stages'].items():
            print(key, 'stage counters (nested, not additive):', json.dumps(stages))
    return 0


def coverage(args):
    import scenario_matrix
    return scenario_matrix.show(args)


def main(argv):
    if argv[:1] == ['run']:
        return runner.main(argv)
    if argv[:1] == ['stage']:
        return stage.main(argv[1:])
    if argv[:1] == ['perf-gate']:
        return perf_gate.main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(required=True)
    cmds.add_parser('stage', help='build cache and verified transfer')
    cmds.add_parser('run', help='serial execution, --id selection, --resume')
    cmds.add_parser('perf-gate', help='fast and ship performance, cancellation, and concurrency gates')
    diagnose.add_parser(cmds)
    p = cmds.add_parser('quick', help='create a new Core diagnostic plan; optionally compare two binaries')
    p.set_defaults(func=quick)
    p.add_argument('plan', type=Path)
    for name in ('model', 'device', 'family', 'quant', 'binary', 'pack', 'audio', 'backend'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--baseline')
    p.add_argument('--reference')
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--timeout', type=int, default=300)
    p.add_argument('--profile', action='store_true', help='capture diagnostic stage counters, not qualification data')
    p = cmds.add_parser('profile', help='extract numeric stage counters from existing Core logs')
    p.add_argument('logs', type=Path, nargs='+')
    p.set_defaults(func=profile)
    p = cmds.add_parser('coverage', help='audit planned cases or original-host snapshots offline')
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--plan', action='append', type=Path, help='plan to check before measurement (repeatable)')
    sources.add_argument('--snapshot', nargs=3, action='append', type=Path, metavar=('PLAN', 'SUMMARY', 'STATE'),
                         help='original plan, JSON summary and plan-relative state (repeatable)')
    p.add_argument('--lane', action='append', help='limit to an OS/backend, e.g. linux/cpu (repeatable)')
    p.add_argument('--json', action='store_true')
    p.set_defaults(func=coverage)
    p = cmds.add_parser('summary', help='inspect the plan without running experiments')
    p.set_defaults(func=show)
    p.add_argument('plan', type=Path)
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--json', action='store_true')
    p.add_argument('--repo', type=Path)
    p.add_argument('--pr-json', type=Path, help='local gh pr view JSON snapshot for --repo')
    p.add_argument('--details', action='store_true')
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, RuntimeError, OverflowError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
