"""Read-only scenario accounting. Never execute plans or re-fingerprint remote inputs."""

from collections import Counter, defaultdict
import hashlib
import json

import runner


# Keep standalone copies of Modelbench usable on isolated hosts. Tested against
# the publication checker's REQUIRED lanes in a full checkout.
LANES = ('macos/cpu', 'macos/metal', 'linux/cpu', 'linux/cuda', 'linux/vulkan',
         'windows/cpu', 'windows/vulkan', 'windows/hip', 'windows/cuda')
QUANTS = ('fp16', 'q8', 'q4')
WORKLOADS = ('short', 'long', 'batch')
CASES = {f'{lane}/{quant}/{work}' for lane in LANES for quant in QUANTS for work in WORKLOADS}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


def _load(raw):
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError('expected a JSON object')
    runner._encode(data)  # Reject non-finite JSON numbers as the runner does.
    return data


def _plan(raw):
    plan = _load(raw)
    matrix = plan.get('matrix')
    if not isinstance(matrix, dict):
        raise ValueError('expected matrix object')
    identity = plan.get('model'), matrix.get('target')
    if not all(isinstance(s, str) and s.strip() for s in identity):
        raise ValueError('coverage requires model and matrix.target')
    conditions = plan.get('conditions')
    runner.validate_plan(plan)
    jobs = {j['id']: j for j in plan['jobs'] if 'check' not in j}
    peers = {p for job in jobs.values() for p in job.get('peers', [])}
    candidates = jobs.keys() - peers
    runner.summary_options(plan, len(candidates))
    cases = matrix.get('cases', {key: key for key in candidates})
    if not isinstance(cases, dict) or not cases or set(cases) != candidates:
        raise ValueError('matrix.cases must name every candidate and no references or checks')
    for key, case in cases.items():
        if not isinstance(case, str) or case not in CASES:
            raise ValueError(f'{key}: expected OS/backend/quant/workload, e.g. linux/cpu/q4/short')
        _, backend, quant, _ = case.split('/')
        if conditions.get('backend', backend) != backend:
            raise ValueError(f'{key}: backend conflicts with plan conditions')
        tag = str(conditions.get('quant', quant)).lower()
        if tag != quant and not (quant in ('q4', 'q8') and tag.startswith(quant + '_')):
            raise ValueError(f'{key}: quant conflicts with plan conditions')
    return identity, cases, jobs, plan['metrics']


def _evidence(raw, model, jobs, metrics, summary, state):
    report = _load(summary.read_bytes())
    binding = report.get('matrix_snapshot')
    if (report.get('model') != model or not isinstance(binding, dict)
            or binding.get('plan_sha256') != hashlib.sha256(raw).hexdigest()
            or not isinstance(binding.get('records'), dict) or not isinstance(report.get('metrics'), dict)):
        raise ValueError('snapshot mismatch: use the original plan and its source-host summary --json')
    valid = {}
    for key, job in jobs.items():
        if key not in binding['records']:
            continue  # Not valid on the source host, even if a previous record exists.
        try:
            record, digest = runner.read_record(runner._directory(state, job), key)
            result = record['result']
            if (digest == binding['records'][key] and isinstance(result, dict)
                    and runner._acceptable(job, result, metrics)
                    and result['metrics'] == report['metrics'].get(key)):
                # Reruns can change times and record checksums without changing
                # the underlying job. They cannot substantiate another case.
                fingerprint = record['fingerprint']
                if isinstance(fingerprint, str) and len(fingerprint) == 64:
                    valid[key] = fingerprint
        except (OSError, ValueError, KeyError, RecursionError):
            continue  # Surface missing or damaged evidence against its scenario.
    return valid


def audit(args):
    lanes = set(args.lane or LANES)
    if not lanes <= set(LANES):
        raise ValueError('unknown lane; choose from ' + ', '.join(LANES))
    expected = {c for c in CASES if c.rsplit('/', 2)[0] in lanes}
    counts = Counter()
    invalid, missing_peers, unpaired = set(), [], set()
    by_fingerprint = defaultdict(set)
    identity = None
    sources = args.snapshot or [(path, None, None) for path in args.plan]
    for path, summary, state in sources:
        raw = path.read_bytes()
        current, cases, jobs, metrics = _plan(raw)
        if identity is not None and current != identity:
            raise ValueError('cannot mix models or matrix targets')
        identity = current
        if summary:
            valid = _evidence(raw, current[0], jobs, metrics, summary, path.parent / state)
        for key, case in cases.items():
            if summary and key in valid:
                by_fingerprint[valid[key]].add(case)
            if case not in expected:
                continue
            counts[case] += 1
            peers = jobs[key].get('peers', [])
            if not peers:
                unpaired.add(case)
            if summary:
                if key not in valid:
                    invalid.add(case)
                missing_peers.extend(f'{case}: {p}' for p in peers if p not in valid)
    for uses in by_fingerprint.values():
        if len(uses) > 1:
            invalid.update(uses & expected)
    missing = expected - counts.keys()
    duplicates = {case for case, n in counts.items() if n > 1}
    valid_count = len(counts.keys() - invalid - duplicates) if args.snapshot else None
    return dict(model=identity[0], target=identity[1], lanes=sorted(lanes), expected=len(expected),
                covered=len(counts), valid=valid_count, missing=sorted(missing), duplicates=sorted(duplicates),
                invalid=sorted(invalid), missing_peers=sorted(set(missing_peers)), unpaired=sorted(unpaired),
                overall='INCOMPLETE' if missing or duplicates or invalid or missing_peers else
                ('EVIDENCE COVERED' if args.snapshot else 'PLAN COVERED'), qualification='not_assessed')


def show(args):
    report = audit(args)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(report['model'], report['target'], ', '.join(report['lanes']))
        print(f"Unique cases: {report['covered']}/{report['expected']}")
        if report['valid'] is not None:
            print(f"Valid candidates: {report['valid']}/{report['expected']}")
        for key in ('missing', 'duplicates', 'invalid', 'missing_peers', 'unpaired'):
            if report[key]:
                print(f"{key}: {', '.join(report[key])}")
        print(report['overall'], '(qualification not assessed)')
    return int(report['overall'] == 'INCOMPLETE')
