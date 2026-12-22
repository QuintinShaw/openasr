# Staging one artifact

Use Python 3.11+ on both ends. Run from this directory or pass the path to
`stage.py`. Each invocation names one file; repeat for other approved files.
There is no directory discovery, provisioning, download or implicit remote
transport. Use trusted, private directories and a single writer. Keep the
cache separate from inputs and destinations. Use only authorized, non-sensitive
files and commands. A digest checks bytes, not provenance.

## Prepare

```sh
python3 stage.py build --input probe.c --input config.h \
  --condition 'clang-18,linux-x86_64,sysroot-v3' \
  --cache .cache --output bin/probe -- \
  sh -ec 'clang -O2 probe.c -o "$STAGE_OUTPUT"'
```

The command runs as an argument vector in the current directory, inheriting
the environment. It must create the fresh file named by `STAGE_OUTPUT` (the
same name in a temporary directory). For an existing build script, copy the
successful result there as its last step. In PowerShell use `$env:STAGE_OUTPUT`
and propagate native command failures. Logs go to stderr. A nonzero exit,
missing file or changed input does not publish the build. Other command side
effects are **not** sandboxed or rolled back.

The key includes ordered input paths and SHA-256 values, command, conditions,
working directory, output basename, host OS and machine. Explicitly include
all relevant sources, lockfiles, scripts and non-secret build conditions
(tool versions, target, environment flags, dependency versions). These are
not inferred. A bad cached digest forces a rebuild. Success prints JSON
with `key`, `hit` and `sha256`.

## Deliver

Local or mounted paths (the staging process runs locally):

```sh
python3 stage.py send bin/probe --to /mnt/run/probe --cache /mnt/cache \
  --sha256 "$EXPECTED_SHA256" --idle 60 --timeout 1800
```

For an explicitly approved remote operation, use an existing binary-clean
wrapper. Example for a preconfigured POSIX SSH alias with the same script
already installed; replace the alias and paths before use:

```sh
python3 stage.py send bin/probe --sha256 "$EXPECTED_SHA256" \
  --min-rate 262144 --grace 10 --via \
  ssh -T -o BatchMode=yes bench-host python3 /opt/bench/stage.py receive \
  --to /work/run/probe --cache /work/cache
```

`--via` consumes all remaining arguments. No shell is added locally. The
wrapper must provide full-duplex binary stdin/stdout, no PTY, prompts, banners
or text pipelines, stderr for logs, and forward exit status. Use the approved
platform wrapper, with remote shell quoting if needed. For mounted paths,
cache checks and assembly still incur mount I/O; use a target-side receiver
to reduce traffic over the link. On Windows, the receiver explicitly uses
binary stdin/stdout; pass a binary-safe executable directly, not a PowerShell
text pipeline. The I/O thread owns both pipes so the watchdog never has to
close a descriptor while a read or write is blocked.

`send` reports JSON `sha256`, `size` and `sent` (payload bytes only). Pin the
optional `--sha256` from a trusted source. The sender hashes before sending,
then negotiates fixed blocks in batches up to 8 MiB. Same-offset destination
bytes or cached chunks must match SHA-256 before reuse. Received chunks are
verified and cached individually; rerun the same command after interruption.
Use the same `--block` size (bytes, default 1048576, range 512–8388608).
Smaller blocks reduce payload for sparse edits but increase hashing, file
count and protocol overhead. Allow space for cached chunks and a complete
temporary output. There is no cache eviction. Keep sources stable.

The receiver rehashes the assembled file before atomic replacement, then
confirms the digest. POSIX permissions are owner-only, preserving the source
executable flag, not other metadata. Use filesystems supporting atomic rename.
`--timeout` limits overall pipe work and `--idle` limits time without a source
hash batch, block negotiation, or payload write (seconds). After the last batch,
`--verify-timeout` (default 300 seconds) replaces `--idle` while awaiting the
final disk verification and acknowledgement. On timeout the sender kills
the direct wrapper, not arbitrary descendants. A lost acknowledgement can mean
the destination was already replaced. Retry to verify. Forced stops may leave
`.stage-*` temporary directories. Build commands are not timed by these flags.

`--min-rate` sets a minimum payload rate in bytes/second (default `0`, off).
`--grace` is the positive sampling window in seconds (default `10`). Only
time spent writing requested payload to the wrapper counts, across batches;
source hashing, cache negotiation, skipped blocks and final verification do
not. After each completed write (up to 16 KiB when enabled), a full window
below the threshold aborts with the observed rate, threshold and elapsed
seconds. A passing window resets the counters. Partial last windows are not
judged. This measures pipe backpressure, not remote disk or network speed;
buffering can hide short slowdowns. Keep `--idle` for fully blocked writes.

Run the isolated tests with `python3 -B test_stage.py`.
