#!/usr/bin/env python3
"""Adapt one OpenASR bench-suite entry to a diagnostic runner job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import timings

MARKER = "__OASR_BENCH_ENTRY__"
FIELDS = ("elapsed_ms", "audio_seconds", "rtf", "peak_rss_bytes", "wer",
          "wer_errors", "wer_ref_words", "text_chars", "segment_count",
          "load_ms", "compute_ms")


def make_job(job_id, binary, family, quant, pack, audio, backend, runs=3, reference=None):
    script = str(Path(__file__).resolve())
    paths = [str(Path(p).resolve()) for p in (binary, pack, audio)]
    binary, pack, audio = paths
    argv = [sys.executable, script, "--binary", binary, "--family", family,
            "--quant", quant, "--pack", pack, "--audio", audio,
            "--backend", backend, "--runs", str(runs)]
    inputs = [script, str(Path(timings.__file__).resolve()), *paths]
    if reference is not None:
        reference = str(Path(reference).resolve())
        argv += ["--reference", reference]
        inputs.append(reference)
    return {"id": job_id, "argv": argv, "inputs": inputs}


def probe(args):
    if args.runs < 1:
        raise ValueError("runs must be positive")
    paths = {key: str(Path(getattr(args, key)).resolve(strict=True))
             for key in ("binary", "pack", "audio")}
    if args.reference is not None:
        paths["reference"] = str(Path(args.reference).resolve(strict=True))
    # JSON strings are TOML basic strings; retain non-BMP characters directly.
    def quote(value):
        return json.dumps(value, ensure_ascii=False)
    config = ('schema_version = 1\n[[entries]]\nid = "probe"\n'
              f'family = {quote(args.family)}\nquant = {quote(args.quant)}\n'
              f'pack_path = {quote(paths["pack"])}\n'
              f'audio_path = {quote(paths["audio"])}\noptional = false\n')
    if "reference" in paths:
        config += f'reference_text_path = {quote(paths["reference"])}\n'
    with tempfile.TemporaryDirectory(prefix="openasr-probe-") as temp:
        root = Path(temp)
        home = root / "home"
        home.mkdir()
        config_path = root / "suite.toml"
        config_path.write_text(config, encoding="utf-8")
        env = os.environ.copy()
        env.update(OPENASR_HOME=str(home), OPENASR_GGML_BACKEND=args.backend,
                   OPENASR_BENCH_SUITE_CAPTURE_TRANSCRIPT="1")
        # Profiling is opt-in and part of the job identity, not inherited accidentally.
        for name in ('OPENASR_TIMING', 'OPENASR_QWEN_ENCODER_PROFILE', 'OPENASR_QWEN_DECODE_PROFILE'):
            if getattr(args, 'profile', False):
                env[name] = '1'
            else:
                env.pop(name, None)
        result = subprocess.run([paths["binary"], "bench-suite", "--config", str(config_path),
                                 "--runs", str(args.runs), "--run-single-entry", "probe"],
                                env=env, cwd=temp, capture_output=True, encoding='utf-8', check=False)
        if result.returncode:
            raise RuntimeError(f"bench-suite exited {result.returncode}: {result.stderr.strip()}")
        lines = [line[len(MARKER):].strip() for line in result.stdout.splitlines()
                 if line.startswith(MARKER)]
        if len(lines) != 1:
            raise ValueError("expected exactly one bench-suite metrics envelope")
        envelope = json.loads(lines[0])
        if not isinstance(envelope, dict) or envelope.get("schema_version") != 1 or not isinstance(envelope.get("metrics"), dict):
            raise ValueError("invalid or skipped bench-suite metrics envelope")
        measured = envelope["metrics"]
        if (measured.get("id"), measured.get("family"), measured.get("quant")) != ("probe", args.family, args.quant):
            raise ValueError("bench-suite entry identity mismatch")
        if not isinstance(measured.get("elapsed_ms"), (int, float)) or isinstance(measured["elapsed_ms"], bool):
            raise ValueError("bench-suite elapsed_ms missing or invalid")
        metrics = {key: measured[key] for key in FIELDS if measured.get(key) is not None}
        output = {"metrics": metrics, "requested_backend": args.backend}
        if getattr(args, 'profile', False):
            output['stages'] = timings.stages(result.stderr.splitlines())
        # Core omits the transcript field for empty text; text_chars proves it.
        text = measured.get("transcription_text")
        if text is None and measured.get("text_chars") == 0:
            text = ""
        if not isinstance(text, str):
            raise ValueError("bench-suite transcript unavailable")
        output["output_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("binary", "family", "quant", "pack", "audio", "backend"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--reference")
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    try:
        print(json.dumps(probe(args), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"core_probe: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
