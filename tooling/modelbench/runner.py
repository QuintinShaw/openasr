"""Serial, resumable execution of trusted local model benchmark plans."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import time


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _object(raw):
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    _encode(value)  # Reject non-finite numbers, including exponent overflow.
    return value


def _load(plan_path):
    return validate_plan(_object(plan_path.read_bytes()))


def validate_plan(plan):
    """Normalize a fresh plan object for inspection or execution in place."""
    jobs = plan.get("jobs")
    if not isinstance(plan.get("conditions"), dict) or not isinstance(jobs, list) or not jobs:
        raise ValueError("expected conditions object and nonempty jobs array")
    tolerance = plan['conditions'].get('tolerance_rel', {})
    if not isinstance(tolerance, dict) or any(type(t) not in (int, float) or not 0 <= t < 1
                                              for t in tolerance.values()):
        raise ValueError('tolerance_rel must map metrics to fractions in [0, 1)')
    # Scope even hand-written plans to the exact model; experiments for another
    # weight must not inherit this model's baseline just because the ID matches.
    if 'model' in plan:
        plan['conditions'] = {'model': plan['model'], 'settings': plan['conditions']}
    ids = set()
    for job in jobs:
        name = job.get("id") if isinstance(job, dict) else None
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError(f"invalid or duplicate job id: {name!r}")
        ids.add(name)
        for key in ("argv", "inputs"):
            items = job.get(key)
            if not isinstance(items, list) or not all(
                isinstance(item, str) and "\0" not in item for item in items
            ):
                raise ValueError(f"{name}: invalid {key}")
        if not job["argv"] or not job["argv"][0] or "" in job["inputs"]:
            raise ValueError(f"{name}: empty path")
        timeout = job.get("timeout_s", 3600)
        if type(timeout) not in (float, int) or not 0 < timeout <= 2**31 - 1:
            raise ValueError(f"{name}: invalid timeout_s")
    metrics = plan.setdefault('metrics', ['rtf'])
    if not isinstance(metrics, list) or not metrics or not all(isinstance(k, str) and k for k in metrics):
        raise ValueError('metrics must be a nonempty list of metric names')
    if any(k not in metrics for k in tolerance):
        raise ValueError('tolerance_rel must reference declared metrics')
    checks = {j['id'] for j in jobs if 'check' in j}
    names = [j['check'] for j in jobs if 'check' in j]
    if any(n not in ('Implementation', 'Quantization', 'Private delivery') for n in names) or len(set(names)) != len(names):
        raise ValueError('invalid or duplicate check')
    peers, exact = set(), set()
    for job in jobs:
        refs = job.get('peers', [])
        if not isinstance(refs, list) or not all(isinstance(p, str) and p in ids - checks for p in refs):
            raise ValueError('peers must list measurement jobs')
        if job['id'] in checks and (refs or not job['inputs']):
            raise ValueError('checks require evidence inputs and cannot have peers')
        peers.update(refs)
        if job.get('exact_output'):
            exact.update([job['id'], *refs])
    for job in jobs:
        if job['id'] in peers and job.get('peers'):
            raise ValueError('references cannot have peers')
        if job['id'] in exact:
            job['exact_output'] = True
    return plan


def summary_options(plan, count):
    metrics = plan.get('metrics', ['rtf'])
    higher = plan.get('higher_is_better', [])
    if not isinstance(higher, list) or not all(k in metrics for k in higher):
        raise ValueError('higher_is_better must be a subset of metrics')
    expected = plan.get('expected', count)
    if type(expected) is not int or expected < count:
        raise ValueError('expected must be at least the number of candidate jobs')
    return metrics, higher, expected


def _acceptable(job, result, metrics):
    if 'check' in job:
        return bool(job['inputs']) and result.get('passed') is True
    if job.get('exact_output'):
        sha = result.get('output_sha256')
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
            return False
    data = result.get('metrics', {})
    return isinstance(data, dict) and all(
        type(data.get(key)) in (int, float) and data[key] >= 0 for key in metrics)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stamp(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _input_digest(path, cache):
    stamp = _stamp(path)
    dev, ino, _, mtime, ctime = stamp
    # Windows ctime is creation time; coarse timestamps can hide same-size edits.
    reliable = os.name == "posix" and dev and ino and mtime and ctime % 1_000_000_000
    if reliable and stamp in cache:
        return cache[stamp]
    digest = _digest(path)
    if _stamp(path) != stamp:
        raise OSError(f"file changed while hashing: {path}")
    if reliable:
        cache[stamp] = digest
    return digest


def _identity(root, conditions, job, cache):
    name = job["argv"][0]
    program = root / name
    if not program.exists() and name == Path(name).name:
        found = shutil.which(name)
        if found:
            program = Path(found).absolute()
    # Preserve the executable symlink when launching (notably Python virtualenvs).
    if not os.access(program, os.X_OK):
        raise OSError(f"not executable: {program}")
    files = [program, *(root / name for name in job["inputs"])]
    machine = platform.uname()
    env_keys = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONPATH")
    # Preserve fingerprints for ordinary runs without graph overrides. An
    # explicitly empty variable can still suppress a model's automatic policy.
    overrides = ("OPENASR_GGML_CPU_THREADS", "OPENASR_GGML_BACKEND",
                 "OPENASR_GGML_USE_SCHEDULER", "OPENASR_GGML_CPU_ACCELERATOR")
    env_keys += tuple(key for key in overrides if key in os.environ)
    identity = {
        "version": 1, "cwd": str(root), "conditions": conditions, "job": job,
        "host": list(machine), "program": str(program),
        "environment": {key: os.getenv(key) for key in env_keys},
        "files": [[str(path.resolve(strict=True)), _input_digest(path, cache)] for path in files],
    }
    return program, hashlib.sha256(_encode(identity)).hexdigest()


def _directory(state, job):
    return state / hashlib.sha256(job["id"].encode()).hexdigest()


def _save(directory, record):
    data = _encode(record)
    temp = directory / "record.tmp"
    temp.write_bytes(hashlib.sha256(data).hexdigest().encode() + b"\n" + data)
    temp.replace(directory / "record")


def _logs(directory):
    return {key: _digest(directory / key) for key in ("stdout", "stderr")}


def read_record(directory, job_id):
    """Verify stored bytes without assuming this is the measurement host."""
    checksum, data = (directory / 'record').read_bytes().split(b'\n', 1)
    digest = hashlib.sha256(data).hexdigest()
    if checksum != digest.encode():
        raise ValueError('invalid record checksum')
    record = _object(data)
    if record['id'] != job_id or record['logs'] != _logs(directory):
        raise ValueError('record identity or log mismatch')
    return record, digest


def _inspect(directory, job, fingerprint):
    row = dict(job=job, status="stale", result=None, elapsed_s=None)
    try:
        path = directory / "record"
        if not path.exists():
            row["status"] = "missing"
            return row
        record, digest = read_record(directory, job['id'])
        if not fingerprint or record['fingerprint'] != fingerprint:
            if isinstance(record['result'], dict):
                row['previous_measurement'] = True
            return row
        status = "failed" if record["result"] is None else "valid"
        row.update(status=status, result=record["result"], elapsed_s=record["elapsed_s"], record_sha256=digest)
    except (OSError, ValueError, KeyError, RecursionError):
        pass  # Incomplete or corrupt evidence never authorizes reuse.
    return row


def inspect_jobs(plan_path: Path, state: Path, *, raw=None) -> list[dict]:
    """Inspect current plan entries without creating state or launching jobs."""
    root = plan_path.absolute().parent
    plan = _load(plan_path) if raw is None else validate_plan(_object(raw))
    cache = {}
    rows = []
    for job in plan["jobs"]:
        try:
            _, fingerprint = _identity(root, plan["conditions"], job, cache)
        except (OSError, RuntimeError):
            fingerprint = None
        row = _inspect(_directory(root / state, job), job, fingerprint)
        if row['status'] == 'valid' and not _acceptable(job, row['result'], plan.get('metrics')):
            row.update(status='failed', result=None)
        rows.append(row)
    return rows


def _last_object(path):
    # Avoid loading arbitrarily long progress logs into memory.
    with path.open("rb") as stream:
        pos = stream.seek(0, os.SEEK_END)
        parts = []
        while pos:
            size = min(pos, 65536)
            pos -= size
            stream.seek(pos)
            chunk = stream.read(size)
            if not parts:
                chunk = chunk.removesuffix(b"\n")
            _, sep, tail = chunk.rpartition(b"\n")
            parts.append(tail)
            if sep:
                break
    return _object(b"".join(reversed(parts)))


def _execute(root, directory, program, job):
    with (directory / "stdout").open("wb") as out, (directory / "stderr").open("wb") as err:
        with subprocess.Popen(
            [program, *job["argv"][1:]], cwd=root, stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, start_new_session=os.name == "posix",
        ) as child:
            try:
                code = child.wait(timeout=job.get("timeout_s", 3600))
            except BaseException:
                if os.name == "posix":
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    try:
                        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"],
                                       timeout=10, capture_output=True)
                    finally:
                        child.kill()
                raise
            if code:
                raise ValueError(f"exit code {code}")


def _run_one(root, state, conditions, job, resume, cache, metrics):
    directory = _directory(state, job)
    program, fingerprint = _identity(root, conditions, job, cache)
    if resume:
        previous = _inspect(directory, job, fingerprint)
        if previous['status'] == 'valid' and _acceptable(job, previous['result'], metrics):
            print(job["id"], "reused", flush=True)
            return True

    if directory.exists():
        history = state / "history" / directory.name
        history.mkdir(parents=True, exist_ok=True)
        directory.rename(history / str(time.time_ns()))
    directory.mkdir()
    record = dict(id=job["id"], fingerprint=fingerprint, result=None, logs=None)
    _save(directory, record)
    start = time.monotonic()
    try:
        try:
            _execute(root, directory, program, job)
        finally:
            record["elapsed_s"] = time.monotonic() - start
        result = _last_object(directory / "stdout")
        if not _acceptable(job, result, metrics):
            raise ValueError('required metrics missing/invalid or check did not pass')
        if _identity(root, conditions, job, cache)[1] != fingerprint:
            raise ValueError("dependencies changed during execution")
        record["result"] = result
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        record["error"] = str(exc)
    record["logs"] = _logs(directory)
    _save(directory, record)
    print(job["id"], record.get("error", "completed"), f"{record['elapsed_s']:.3f}s", flush=True)
    return record["result"] is not None


def _lock(stream):
    # OS locks are released on process exit; never unlink a live lock file.
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("plan", type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--id", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        plan = _load(args.plan)
        root = args.plan.absolute().parent
        state = root / args.state
        selected = set(args.id)
        unknown = selected.difference(job["id"] for job in plan["jobs"])
        if unknown:
            raise ValueError(f"unknown job ids: {sorted(unknown)}")
        state.mkdir(parents=True, exist_ok=True)
        with (state / ".lock").open("a+b") as lock:
            try:
                _lock(lock)
            except OSError as exc:
                raise ValueError(f"cannot lock state {state}: {exc}") from exc
            cache = {}
            ok = True
            for job in plan["jobs"]:
                if selected and job["id"] not in selected:
                    continue
                try:
                    if not _run_one(root, state, plan["conditions"], job, args.resume, cache, plan.get('metrics')):
                        ok = False
                except (OSError, RuntimeError) as exc:
                    print(job["id"], exc, flush=True)
                    ok = False
            return 0 if ok else 1
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
