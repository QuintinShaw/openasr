import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills/openasr/scripts"))
import retry_truncated


class RetryTruncatedTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.transcript = root / "original.json"
        self.audio = root / "original.wav"
        self.output = root / "review"
        self.frames = bytes(range(120))
        with wave.open(str(self.audio), "wb") as audio:
            audio.setparams((2, 2, 10, 0, "NONE", "not compressed"))
            audio.writeframes(self.frames)

    def run_tool(self, records, *flags, **metadata):
        self.transcript.write_text(
            json.dumps({"text": "Original", "segments": [], "truncated": records, **metadata}),
            encoding="utf-8",
        )
        return retry_truncated.main([
            str(self.transcript), str(self.audio), "--output-dir", str(self.output),
            "--openasr", "stub-openasr", *flags,
        ])

    def test_runs_only_eligible_windows_and_preserves_crop_bytes(self):
        source_range = {"start_seconds": 1.20000005, "end_seconds": 1.70000005}
        guard = {"reason": retry_truncated.REPEAT_GUARD, "source_audio_range": source_range}
        records = [
            {"reason": "budget-exhausted", "source_audio_range": source_range},
            {"reason": retry_truncated.REPEAT_GUARD},
            guard,
        ]
        candidate = {
            "text": "Candidate",
            "segments": [{"start": 0.0, "end": 0.3, "text": "Candidate"}],
            "truncated": [{"reason": "budget-exhausted"}],
        }

        def mock_cli(command, **kwargs):
            self.assertEqual(command[:-1], [
                "stub-openasr", "transcribe", "--offline", "--backend", "native",
                "--segment-mode", "energy",
                "--chunk-seconds", "6", "--segment-overlap-seconds", "0",
                "--vad-padding-ms", "0", "--format", "verbose_json",
                "--model", "example-model", "--language", "en",
            ])
            with wave.open(command[-1], "rb") as clip:
                self.assertEqual(clip.getparams()[:4], (2, 2, 10, 5))
                self.assertEqual(clip.readframes(5), self.frames[48:68])
            return subprocess.CompletedProcess(command, 0, json.dumps(candidate).encode(), b"")

        original_audio = self.audio.read_bytes()
        with patch("retry_truncated.subprocess.run", side_effect=mock_cli) as launch:
            self.assertEqual(
                self.run_tool(
                    records, "--model", "example-model", "--language", "en",
                    duration=0.9, segments=[{"start": 0.0, "end": 0.9, "text": "Original"}],
                ),
                0,
            )
            launch.assert_called_once()
        report = json.loads((self.output / "review.json").read_bytes())
        self.assertIn("relative to the cropped WAV", report["candidate_time_domain"])
        self.assertIn("its own decode window", report["candidate_time_domain"])
        skipped_budget, skipped_range, retried = report["windows"]
        self.assertEqual(skipped_budget["status"], "skipped_reason")
        self.assertEqual(skipped_range["status"], "skipped_missing_source_audio_range")
        self.assertEqual(retried["candidate_time_origin_seconds"], 1.2)
        self.assertEqual(retried["candidate"], candidate)
        self.assertTrue(retried["candidate_truncated"])
        self.assertEqual(retried["original_truncation"], guard)
        self.assertEqual(list(self.output.iterdir()), [self.output / "review.json"])
        self.assertEqual(json.loads(self.transcript.read_bytes())["text"], "Original")
        self.assertEqual(self.audio.read_bytes(), original_audio)

    def test_retries_remaining_subwindow_from_original_frames_once(self):
        def record(start, end):
            return {"reason": retry_truncated.REPEAT_GUARD, "source_audio_range": {
                "start_seconds": start, "end_seconds": end,
            }}

        parent = record(1.0, 2.0)
        child = record(0.2, 0.8)
        outputs = [
            {"text": "First", "segments": [], "truncated": [child, record(0, 1)]},
            {"text": "Second", "segments": [], "truncated": [record(0, 0.3)]},
        ]
        crops = []
        def mock_cli(command, **kwargs):
            with wave.open(command[-1], "rb") as clip:
                crops.append(clip.readframes(clip.getnframes()))
            return subprocess.CompletedProcess(command, 0, json.dumps(outputs.pop(0)).encode(), b"")

        with patch("retry_truncated.subprocess.run", side_effect=mock_cli):
            self.assertEqual(self.run_tool([parent], "--model", "example"), 0)
        result = json.loads((self.output / "review.json").read_bytes())["windows"][0]
        self.assertEqual(crops, [self.frames[40:80], self.frames[48:72]])
        narrower, same = result["remaining_windows"]
        self.assertEqual(narrower["source_wav_frames"]["start_frame"], 12)
        self.assertEqual(narrower["candidate_time_origin_seconds"], 1.2)
        self.assertTrue(narrower["candidate_truncated"])
        self.assertNotIn("remaining_windows", narrower)
        self.assertEqual(same["status"], "skipped_same_window")
        self.assertEqual(result["candidate"]["text"], "First")

    def test_malformed_candidate_does_not_lose_other_review_results(self):
        records = [
            {"reason": retry_truncated.REPEAT_GUARD,
             "source_audio_range": {"start_seconds": i, "end_seconds": i + 1}}
            for i in range(3)
        ]
        outputs = [
            b'{"text":"a","segments":[],"duration":1e500}',
            br'{"text":"\ud800","segments":[]}',
            b'{"text":"ok","segments":[]}',
        ]
        with patch("retry_truncated.subprocess.run", side_effect=[
            subprocess.CompletedProcess([], 0, raw, b"") for raw in outputs
        ]):
            self.assertEqual(self.run_tool(records, "--model", "example"), 1)
        windows = json.loads((self.output / "review.json").read_bytes())["windows"]
        self.assertEqual([w["status"] for w in windows], ["failed", "failed", "candidate_for_review"])

    def test_rejects_invalid_ranges_before_creating_output(self):
        for start, end in [(-0.1, 1), (1, 1), (2, 1), (0, 4), (True, 2), (0, float("inf"))]:
            with self.subTest(start=start, end=end):
                record = {
                    "reason": retry_truncated.REPEAT_GUARD,
                    "source_audio_range": {"start_seconds": start, "end_seconds": end},
                }
                with patch("retry_truncated.subprocess.run") as launch:
                    with self.assertRaises(SystemExit) as error:
                        self.run_tool([record], "--model", "example-model")
                    self.assertEqual(error.exception.code, 1)
                    launch.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_rejects_output_path_matching_input(self):
        self.output = self.audio
        before = self.audio.read_bytes()
        with patch("retry_truncated.subprocess.run") as launch:
            with self.assertRaises(SystemExit) as error:
                self.run_tool([], "--model", "example-model")
            self.assertEqual(error.exception.code, 1)
            launch.assert_not_called()
        self.assertEqual(self.audio.read_bytes(), before)

    def test_clamps_eof_rounding_for_high_rate_audio_and_real_long_wav(self):
        for rate, frame_count, start, end in [
            (192000, 192000, 0.5, 1.0000625),
            (16000, 62312006, 3880, 3894.5005),
        ]:
            with self.subTest(rate=rate, end=end):
                self.assertEqual(
                    retry_truncated.source_frames(
                        {"start_seconds": start, "end_seconds": end}, rate, frame_count,
                    ),
                    (round(start * rate), frame_count),
                )
                with self.assertRaisesRegex(ValueError, "exceeds WAV duration"):
                    retry_truncated.source_frames(
                        {"start_seconds": start, "end_seconds": end + 0.01}, rate, frame_count,
                    )

    def test_reports_skips_without_invoking_openasr(self):
        records = [
            {"reason": "budget-exhausted", "source_audio_range": {
                "start_seconds": 0.0, "end_seconds": 3.0,
            }},
            {"reason": retry_truncated.REPEAT_GUARD},
        ]
        with patch("retry_truncated.subprocess.run") as launch:
            self.assertEqual(self.run_tool(records, "--model", "example-model"), 0)
            launch.assert_not_called()
        windows = json.loads((self.output / "review.json").read_bytes())["windows"]
        self.assertEqual(
            [window["status"] for window in windows],
            ["skipped_reason", "skipped_missing_source_audio_range"],
        )

    def test_continues_after_child_failure_and_malformed_stdout(self):
        records = [
            {"reason": retry_truncated.REPEAT_GUARD,
             "source_audio_range": {"start_seconds": start, "end_seconds": start + 1}}
            for start in range(3)
        ]
        results = [
            subprocess.CompletedProcess([], 3, b"", b"local pack unavailable"),
            subprocess.CompletedProcess([], 0, b'{"text":"incomplete response"}', b""),
            subprocess.CompletedProcess([], 0, b'{"text":"Last","segments":[]}', b""),
        ]
        with patch("retry_truncated.subprocess.run", side_effect=results) as launch:
            self.assertEqual(self.run_tool(records, "--model-pack", "pack.oasr"), 1)
            self.assertEqual(launch.call_count, 3)
            self.assertEqual(launch.call_args.args[0][-3:-1], ["--model-pack", "pack.oasr"])
        windows = json.loads((self.output / "review.json").read_bytes())["windows"]
        self.assertEqual(
            [window["status"] for window in windows],
            ["failed", "failed", "candidate_for_review"],
        )
        self.assertIn("local pack unavailable", windows[0]["error"])
        self.assertNotIn("candidate", windows[1])
        self.assertFalse(windows[2]["candidate_truncated"])


if __name__ == "__main__":
    unittest.main()
