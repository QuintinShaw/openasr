#!/usr/bin/env python3
"""Adapt one OpenASR bench-entry entry to a diagnostic runner job."""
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
PROFILE_FLAGS = ('OPENASR_TIMING', 'OPENASR_QWEN_ENCODER_PROFILE', 'OPENASR_QWEN_DECODE_PROFILE',
                 'OPENASR_COHERE_DEBUG_TIMINGS', 'OPENASR_FIRERED_LLM_PROFILE')
# Whisper's graph timer also logs token IDs. Seq2seq can write tokens to a separate file.
BLOCKED_DIAGNOSTICS = (
    'OPENASR_COHERE_DEBUG_TOKENS', 'OPENASR_COHERE_DEBUG_ENCODER',
    'OPENASR_COHERE_DEBUG_ENCODER_BUILD', 'OPENASR_COHERE_DEBUG_CONV_DIMS',
    'OPENASR_COHERE_DEBUG_BN_FOLD', 'OPENASR_QWEN_PREFILL_ALLOCATION_PROFILE', 'OPENASR_MOSS_TD_PROFILE',
    'OPENASR_SEQ2SEQ_TRACE_FILE', 'OPENASR_SEQ2SEQ_TRACE_MODE', 'OPENASR_SEQ2SEQ_TRACE_PROVIDER',
    'OPENASR_SEQ2SEQ_TRACE_DEVICE', 'OPENASR_WHISPER_GGML_TRACE', 'OPENASR_WHISPER_GGML_TRACE_TOPK',
    'OPENASR_WHISPER_GGML_TRACE_PRELUDE', 'OPENASR_WHISPER_GGML_TRACE_ENCODER',
    'OPENASR_WHISPER_GGML_TRACE_ENCODER_LAYER0', 'OPENASR_WHISPER_MEL_TRACE', 'OPENASR_XASR_PROFILE',
)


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
    command = [paths["binary"], "bench-entry", "--id", "probe", "--family", args.family,
               "--quant", args.quant, "--pack", paths["pack"], "--audio", paths["audio"],
               "--runs", str(args.runs)]
    if "reference" in paths:
        command += ["--reference", paths["reference"]]
    with tempfile.TemporaryDirectory(prefix="openasr-probe-") as temp:
        home = Path(temp) / "home"
        home.mkdir()
        env = os.environ.copy()
        env.update(OPENASR_HOME=str(home), OPENASR_GGML_BACKEND=args.backend)
        # Old binaries still read legacy switches, even when their value is '0'.
        profile = getattr(args, 'profile', False)
        for name in tuple(env):
            if (name in PROFILE_FLAGS + BLOCKED_DIAGNOSTICS or name == 'OPENASR_DIAGNOSTICS'
                    or name.startswith(('OPENASR_COHERE_DEBUG_', 'OPENASR_SEQ2SEQ_TRACE_',
                                        'OPENASR_WHISPER_GGML_TRACE'))
                    or name in ('OPENASR_LOG_GGML_BACKEND_INIT', 'OPENASR_LOG_GGML_CONTEXTS',
                                'OPENASR_RECEIPT_MEMORY_NOTES', 'OPENASR_DIARIZE_DEBUG')):
                env.pop(name, None)
        if profile:
            env['OPENASR_DIAGNOSTICS'] = 'timing'
        result = subprocess.run(command, env=env, cwd=temp, capture_output=True,
                                encoding="utf-8", check=False)
        if result.returncode:
            raise RuntimeError(f"bench-entry exited {result.returncode}")
        lines = [line[len(MARKER):].strip() for line in result.stdout.splitlines()
                 if line.startswith(MARKER)]
        if len(lines) != 1:
            raise ValueError("expected exactly one bench-entry metrics envelope")
        envelope = json.loads(lines[0])
        if not isinstance(envelope, dict) or envelope.get("schema_version") != 2 or not isinstance(envelope.get("metrics"), dict):
            raise ValueError("invalid bench-entry metrics envelope")
        measured = envelope["metrics"]
        if (measured.get("id"), measured.get("family"), measured.get("quant")) != ("probe", args.family, args.quant):
            raise ValueError("bench-entry entry identity mismatch")
        if not isinstance(measured.get("elapsed_ms"), (int, float)) or isinstance(measured["elapsed_ms"], bool):
            raise ValueError("bench-entry elapsed_ms missing or invalid")
        metrics = {key: measured[key] for key in FIELDS if measured.get(key) is not None}
        output = {"metrics": metrics, "requested_backend": args.backend}
        if profile:
            output['stages'] = timings.stages(result.stderr.splitlines())
        text = measured.get("transcription_text")
        if not isinstance(text, str):
            raise ValueError("bench-entry transcript unavailable")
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
