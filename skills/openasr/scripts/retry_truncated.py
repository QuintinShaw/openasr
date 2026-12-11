#!/usr/bin/env python3
"""Generate local review candidates for repeat-guard truncation windows."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
import wave


REPEAT_GUARD = "degenerate-repeat-guard"
PREPARED_SAMPLE_RATE = 16000


def float32_spacing(value):
    return math.ldexp(1.0, math.frexp(value)[1] - 24)


def read_response(raw):
    response = json.loads(raw)
    if (
        not isinstance(response, dict)
        or not isinstance(response.get("text"), str)
        or not isinstance(response.get("segments"), list)
    ):
        raise ValueError("expected an OpenASR JSON response with text and segments")
    truncated = response.get("truncated", [])
    if not isinstance(truncated, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("reason"), str)
        for item in truncated
    ):
        raise ValueError("expected a list of truncation records")
    # Python accepts unpaired surrogates and non-finite numbers on input.
    # Catch them per window before they can corrupt the combined review file.
    for fragment in json.JSONEncoder(ensure_ascii=False, allow_nan=False).iterencode(response):
        fragment.encode("utf-8")
    return response


def source_frames(source_range, rate, frame_count):
    if not isinstance(source_range, dict):
        raise ValueError("expected source_audio_range with start_seconds and end_seconds")
    start = source_range.get("start_seconds")
    end = source_range.get("end_seconds")
    if (
        type(start) not in (int, float)
        or type(end) not in (int, float)
        or not 0 <= start < end
        or not math.isfinite(end)
    ):
        raise ValueError("expected a finite, nonnegative, increasing source audio range")
    # The published times are floating-point seconds. Recover the nearest
    # frame boundaries to avoid an off-by-one from representation error.
    duration = frame_count / rate
    # A source EOF can fall between prepared 16 kHz frames. OpenASR then
    # converts the prepared frame count to f32, divides in f32, and prints
    # the result as decimal seconds. Allow those errors only at the end.
    prepared_frames = duration * PREPARED_SAMPLE_RATE
    eof_tolerance = (
        (1 + float32_spacing(prepared_frames)) / PREPARED_SAMPLE_RATE
        + 2 * float32_spacing(duration)
        + 0.5 / rate
    )
    if end > duration + eof_tolerance:
        raise ValueError("source audio range exceeds WAV duration")
    first = round(start * rate)
    stop = min(round(end * rate), frame_count)
    if not 0 <= first < stop <= frame_count:
        raise ValueError("source audio range does not select a nonempty WAV frame interval")
    return first, stop


def prepare_windows(response, rate, frame_count, *, parent_start=None):
    windows = []
    for index, item in enumerate(response.get("truncated", []), start=1):
        window = {"truncated_index": index, "original_truncation": item}
        windows.append(window)
        if item["reason"] != REPEAT_GUARD:
            window["status"] = "skipped_reason"
        elif item.get("source_audio_range") is None:
            window["status"] = "skipped_missing_source_audio_range"
        else:
            try:
                first, stop = source_frames(item["source_audio_range"], rate, frame_count)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"truncated record {index}: {error}") from error
            if parent_start is not None:
                if first == 0 and stop == frame_count:
                    window["status"] = "skipped_same_window"
                first += parent_start
                stop += parent_start
            window["source_wav_frames"] = {
                "start_frame": first,
                "end_frame_exclusive": stop,
                "sample_rate_hz": rate,
            }
            window["candidate_time_origin_seconds"] = first / rate
    return windows


def crop(source, destination, first, stop):
    source.setpos(first)
    frame_size = source.getnchannels() * source.getsampwidth()
    with wave.open(str(destination), "wb") as clip:
        clip.setparams(source.getparams())
        remaining = stop - first
        while remaining:
            count = min(remaining, 65536)
            data = source.readframes(count)
            if len(data) != count * frame_size:
                raise ValueError("WAV ended before the requested frame boundary")
            clip.writeframesraw(data)
            remaining -= count


def decode_window(source, window, command, output_dir):
    if "status" in window:
        return
    frames = window["source_wav_frames"]
    try:
        with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
            clip = Path(scratch).resolve() / "window.wav"
            crop(source, clip, frames["start_frame"], frames["end_frame_exclusive"])
            result = subprocess.run(
                [*command, str(clip)],
                capture_output=True, stdin=subprocess.DEVNULL, check=False,
            )
        if result.returncode:
            error = result.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"openasr exited {result.returncode}: {error}")
        candidate = read_response(result.stdout)
        window["candidate"] = candidate
        window["candidate_truncated"] = bool(candidate.get("truncated"))
        window["status"] = "candidate_for_review"
    except (OSError, EOFError, ValueError, wave.Error) as error:
        window["status"] = "failed"
        window["error"] = str(error)


def run_windows(args):
    original = read_response(args.transcript.read_bytes())
    command = [
        args.openasr, "transcribe",
        "--offline", "--backend", "native", "--segment-mode", "energy",
        "--chunk-seconds", "6", "--segment-overlap-seconds", "0",
        "--vad-padding-ms", "0", "--format", "verbose_json",
    ]
    if args.model_pack is not None:
        command.extend(("--model-pack", str(args.model_pack)))
    else:
        command.extend(("--model", args.model))
    if args.language is not None:
        command.extend(("--language", args.language))

    with wave.open(str(args.audio), "rb") as source:
        windows = prepare_windows(original, source.getframerate(), source.getnframes())
        # Exclusive creation covers existing paths, including symlinks and both inputs.
        args.output_dir.mkdir()
        failed = False
        for window in windows:
            decode_window(source, window, command, args.output_dir)
            failed |= window["status"] == "failed"
            if not window.get("candidate_truncated"):
                continue
            # The first pass can still flag a smaller region. Retry that region
            # once without its previous slice context, keeping both candidates.
            frames = window["source_wav_frames"]
            first = frames["start_frame"]
            try:
                remaining = prepare_windows(
                    window["candidate"], frames["sample_rate_hz"],
                    frames["end_frame_exclusive"] - first, parent_start=first,
                )
            except ValueError as error:
                window["remaining_windows_error"] = str(error)
                failed = True
                continue
            window["remaining_windows"] = remaining
            for child in remaining:
                decode_window(source, child, command, args.output_dir)
                failed |= child["status"] == "failed"

    report = {
        "candidate_time_domain": (
            "Candidate segment, word and subtitle timestamps and candidate "
            "source_audio_range are relative to the cropped WAV. "
            "Add candidate_time_origin_seconds for original WAV time. "
            "covers_up_to_seconds is relative to its own decode window."
        ),
        "windows": windows,
    }
    with (args.output_dir / "review.json").open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, help="original OpenASR verbose_json")
    parser.add_argument("audio", type=Path, help="matching uncompressed PCM WAV")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model")
    model.add_argument("--model-pack", type=Path)
    parser.add_argument("--openasr", default="openasr", help="local OpenASR executable")
    parser.add_argument("--language", help="language used for the original request")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for review.json")
    args = parser.parse_args(argv)
    try:
        return run_windows(args)
    except (OSError, EOFError, ValueError, wave.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
