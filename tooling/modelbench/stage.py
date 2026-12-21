"""Build or stage one explicit file. See STAGING.md for the transport contract."""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time


BATCH = 8 << 20
HEADER = struct.Struct('!4sQI?32s')  # protocol, size, block size, executable, SHA-256


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').digest()


def checked(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f'expected a regular file: {path}')
    return path


@contextmanager
def staging(output):
    checked(output).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.stage-') as d:
        yield Path(d) / output.name


def publish(source, output, expected):
    with staging(output) as temp:
        shutil.copy(source, temp)
        if digest(temp) != expected:
            raise ValueError('copy digest mismatch')
        temp.replace(output)


def fingerprint(args):
    inputs = [(str(checked(p).absolute()), digest(p).hex()) for p in args.input]
    spec = ['build1', platform.system(), platform.machine(), str(Path.cwd()),
            args.output.name, args.command, args.condition, inputs]
    return hashlib.sha256(json.dumps(spec).encode()).hexdigest()


def build(args):
    if not args.command or args.command[0] != '--' or len(args.command) < 2:
        raise ValueError('supply -- COMMAND [ARG ...]')
    if any(p.resolve() == args.output.resolve() for p in args.input):
        raise ValueError('output must not replace an input')
    key = fingerprint(args)
    artifact = checked(args.cache / 'builds' / key)
    checksum = checked(artifact.with_suffix('.sha256'))
    hit = False
    if artifact.exists() and checksum.exists():
        expected = digest(artifact)
        hit = checksum.read_bytes() == expected.hex().encode()
    if not hit:
        with staging(args.output) as fresh:
            env = dict(os.environ, STAGE_OUTPUT=str(fresh.absolute()))
            subprocess.run(args.command[1:], env=env, stdout=sys.stderr, check=True)
            expected = digest(checked(fresh))
            if fingerprint(args) != key:
                raise ValueError('build inputs changed')
            publish(fresh, artifact, expected)
            with staging(checksum) as temp:
                temp.write_bytes(expected.hex().encode())
                temp.replace(checksum)
            fresh.replace(args.output)
    else:
        publish(artifact, args.output, expected)
    return dict(key=key, hit=hit, sha256=expected.hex())


def read(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise ValueError('unexpected end of transfer')
        data.extend(chunk)
    return bytes(data)


def write(stream, data):
    view = memoryview(data)
    while view:
        count = stream.write(view)
        if not count:
            raise ValueError('short write')
        view = view[count:]
    stream.flush()


def batches(size, block):
    if not 512 <= block <= BATCH:
        raise ValueError(f'block size must be 512..{BATCH} bytes')
    stride = BATCH // block * block
    for start in range(0, size, stride):
        yield [min(block, size - i) for i in range(start, min(size, start + stride), block)]


def matches(data, length, expected):
    return len(data) == length and hashlib.sha256(data).digest() == expected


def receive(args):
    src, reply = sys.stdin.buffer, sys.stdout.buffer
    if os.name == 'nt':
        import msvcrt
        for stream in (src, reply):
            msvcrt.setmode(stream.fileno(), os.O_BINARY)
    magic, size, block, executable, expected = HEADER.unpack(read(src, HEADER.size))
    if magic != b'STG1':
        raise ValueError('invalid staging protocol')
    dest = checked(args.to)
    with staging(dest) as temp:
        old = dest.open('rb') if dest.exists() else nullcontext()
        with old as base, temp.open('xb') as out:
            for lengths in batches(size, block):
                hashes = read(src, 32 * len(lengths))
                parts = []
                for i, length in enumerate(lengths):
                    sha = hashes[i * 32:(i + 1) * 32]
                    data = base.read(length) if base else b''
                    path = args.cache / 'chunks' / sha.hex()
                    if not matches(data, length, sha):
                        data = None
                        if checked(path).exists():
                            with path.open('rb') as cached:
                                candidate = cached.read(length + 1)
                            if matches(candidate, length, sha):
                                data = candidate
                    parts.append((path, sha, length, data))
                write(reply, bytes(data is None for _, _, _, data in parts))
                for path, sha, length, data in parts:
                    if data is None:
                        data = read(src, length)
                        if not matches(data, length, sha):
                            raise ValueError('chunk digest mismatch')
                        with staging(path) as part:
                            part.write_bytes(data)
                            part.replace(path)
                    out.write(data)
        if digest(temp) != expected:
            raise ValueError('file digest mismatch')
        if os.name != 'nt':
            temp.chmod(0o700 if executable else 0o600)
        temp.replace(dest)
    write(reply, expected)


def transfer(args, proc, progress, verifying):
    source = checked(args.file)
    stat = source.stat()
    h = hashlib.sha256()
    with source.open('rb') as f:
        while data := f.read(BATCH):
            h.update(data)
            progress.set()
        expected = h.digest()
        if args.sha256 is not None and expected.hex() != args.sha256.lower():
            raise ValueError('source digest mismatch')
        f.seek(0)
        write(proc.stdin, HEADER.pack(b'STG1', stat.st_size, args.block,
                                      bool(stat.st_mode & 0o111), expected))
        sent = window_bytes = 0
        window_seconds = 0.0
        for lengths in batches(stat.st_size, args.block):
            parts = [read(f, n) for n in lengths]
            write(proc.stdin, b''.join(hashlib.sha256(p).digest() for p in parts))
            needed = read(proc.stdout, len(parts))
            progress.set()
            for flag, part in zip(needed, parts):
                if flag not in (0, 1):
                    raise ValueError('invalid receiver response')
                if not flag:
                    continue
                # Bound the interval between samples even with multi-MiB blocks.
                step = 16384 if args.min_rate else len(part)
                for offset in range(0, len(part), step):
                    chunk = memoryview(part)[offset:offset + step]
                    start = time.monotonic()
                    write(proc.stdin, chunk)
                    window_seconds += time.monotonic() - start
                    window_bytes += len(chunk)
                    sent += len(chunk)
                    progress.set()
                    if args.min_rate and window_seconds >= args.grace:
                        rate = window_bytes / window_seconds
                        if rate < args.min_rate:
                            raise TimeoutError(f'payload rate {rate:.1f} B/s below --min-rate '
                                               f'{args.min_rate:g} B/s over {window_seconds:.2f}s')
                        window_bytes = 0
                        window_seconds = 0.0
    proc.stdin.close()
    # No more payload progress is possible while the receiver rereads the file.
    verifying.set()
    progress.set()
    if read(proc.stdout, 32) != expected or proc.wait() != 0:
        raise ValueError('receiver did not confirm digest')
    return dict(sha256=expected.hex(), size=stat.st_size, sent=sent)


def send(args):
    if not 512 <= args.block <= BATCH:
        raise ValueError(f'block size must be 512..{BATCH} bytes')
    command = args.via
    if command is None and args.to and args.cache:
        command = [sys.executable, __file__, 'receive', '--to', str(args.to), '--cache', str(args.cache)]
    elif not command or args.to or args.cache:
        raise ValueError('supply either --to FILE --cache DIR or --via COMMAND ...')
    if not all(math.isfinite(t) and t > 0 for t in (args.timeout, args.idle, args.grace, args.verify_timeout)):
        raise ValueError('timeouts and --grace must be finite and positive')
    if not math.isfinite(args.min_rate) or args.min_rate < 0:
        raise ValueError('--min-rate must be finite and nonnegative')
    progress = threading.Event()
    verifying = threading.Event()
    result = []
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)

    # Anonymous pipes are not selectable on Windows. Keep the watchdog off the I/O thread.
    def run():
        try:
            # Only this thread closes the pipes: a concurrent CRT close can block on Windows.
            with proc.stdin, proc.stdout:
                report = transfer(args, proc, progress, verifying)
            result.append(report)
        except Exception as exc:
            result.append(exc)
        finally:
            progress.set()

    deadline = time.monotonic() + args.timeout
    try:
        threading.Thread(target=run, daemon=True).start()
        while not result:
            remaining = deadline - time.monotonic()
            limit = args.verify_timeout if verifying.is_set() else args.idle
            if remaining <= 0 or not progress.wait(min(remaining, limit)):
                raise TimeoutError('transfer deadline or idle limit exceeded')
            progress.clear()
        if isinstance(result[0], Exception):
            raise result[0]
        return result[0]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    b = commands.add_parser('build', help='build to STAGE_OUTPUT or restore a verified build')
    b.set_defaults(action=build)
    b.add_argument('--input', required=True, type=Path, action='append')
    b.add_argument('--condition', required=True, action='append', help='toolchain, target, flags, etc.')
    b.add_argument('--cache', required=True, type=Path)
    b.add_argument('--output', required=True, type=Path)
    b.add_argument('command', nargs=argparse.REMAINDER)
    s = commands.add_parser('send', help='stage a file locally or through a binary pipe')
    s.set_defaults(action=send)
    s.add_argument('file', type=Path)
    s.add_argument('--sha256')
    s.add_argument('--block', type=int, default=1 << 20)
    s.add_argument('--timeout', type=float, default=1800)
    s.add_argument('--idle', type=float, default=60)
    s.add_argument('--verify-timeout', type=float, default=300, help='final digest/ack limit in seconds')
    s.add_argument('--min-rate', type=float, default=0, help='minimum payload bytes/s (0 disables)')
    s.add_argument('--grace', type=float, default=10, help='payload sampling window in seconds')
    s.add_argument('--via', nargs=argparse.REMAINDER, help='explicit receiver command and arguments')
    r = commands.add_parser('receive', help='binary pipe endpoint for send')
    r.set_defaults(action=receive)
    for p in (s, r):
        p.add_argument('--to', type=Path, required=p is r)
        p.add_argument('--cache', type=Path, required=p is r)
    args = parser.parse_args(argv)
    try:
        report = args.action(args)
        if report is not None:
            print(json.dumps(report))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f'stage: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
