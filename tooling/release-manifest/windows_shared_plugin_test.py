import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import windows_shared_plugin as shared


class SharedPluginTest(unittest.TestCase):
    def setUp(self):
        self.rows = json.loads(shared.MATRIX.read_bytes())
        self.hip = shared.plan("hip", self.rows)

    def test_physical_targets_follow_the_screened_matrix(self):
        self.assertEqual(
            shared.plan("cuda", self.rows),
            ["75-real", "80-real", "90-real", "120-real"],
        )
        self.assertEqual(len(self.hip), 11)
        for provider in ("cuda", "hip"):
            plugin = next(
                row
                for row in self.rows
                if row.get("provider") == provider and row["distribution"] == "plugin"
            )
            for changed in (
                self.rows + [plugin],
                [r for r in self.rows if r != plugin],
            ):
                with self.assertRaises(ValueError):
                    shared.plan(provider, changed)

    def test_cuda_control_requires_one_screened_target_and_an_intact_matrix(self):
        for sm in ("86", "89"):
            self.assertEqual(
                shared.plan("cuda", self.rows, cuda_control=sm), [sm + "-real"]
            )
        for sm in ("", "87", "86;89", "86-virtual"):
            with self.assertRaises(ValueError):
                shared.plan("cuda", self.rows, cuda_control=sm)
        with self.assertRaises(ValueError):
            shared.plan("hip", self.rows, cuda_control="86")
        with self.assertRaisesRegex(ValueError, "target matrix"):
            shared.plan("cuda", self.rows * 2, cuda_control="86")

    def test_each_operator_has_only_one_route_per_device(self):
        for name in (
            "mmq.cu",
            "mmq-instance-q4_0.cu",
            "mm.cu",
            "mmvq.cu",
            "mmf.cu",
            "ggml-cuda.cu",
            "fusion.cu",
            "gated-delta-net-mma.cu",
            "add-id.cu",
        ):
            common = name == "add-id.cu"
            arches = shared.hip_targets(name, self.hip)
            self.assertEqual(len(arches), 3 if common else 10)
            self.assertIn("gfx10-3-generic", arches)
            self.assertIn("gfx12-generic", arches)
            for arch in self.hip[3:]:
                self.assertEqual(
                    ("gfx11-generic" in arches, arch in arches), (common, not common)
                )

    def test_launcher_prunes_before_compilation_and_fails_closed(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "OPENASR_HIP_RECORDS": tmp,
                    "OPENASR_HIP_GPU_TARGETS": ";".join(self.hip),
                },
            ),
            patch.object(shared.subprocess, "run") as run,
        ):
            run.return_value.returncode = 7
            cases = [
                ("host.cpp", []),
                ("mmq.cu", ["gfx11-generic"]),
                ("mm.cu", ["gfx11-generic"]),
                ("fattn-tile-instance-q8_0-q8_0-dkq128-dv128.cu", self.hip[3:]),
                ("fattn-tile-instance-q4_0-q4_0-dkq128-dv128.cu", self.hip[3:]),
                ("add-id.cu", self.hip[3:]),
            ]
            for name, dropped in cases:
                command = ["clang++", "-c", "path/" + name]
                self.assertEqual(shared.launch(command), 7)
                run.assert_called_with(
                    command + ["--no-offload-arch=" + a for a in dropped]
                )
            with self.assertRaisesRegex(ValueError, "unreviewed HIP source"):
                shared.launch(["clang++", "unknown.cu"])
            with self.assertRaises(FileExistsError):
                shared.launch(["clang++", "mmq.cu"])
            with self.assertRaises(ValueError):
                shared.verify_units(Path(tmp), self.hip)
            self.assertEqual(run.call_count, len(cases))

    def test_pack_cannot_substitute_a_different_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            pack = Path(tmp)
            file = pack / "openasr-backend-build-v1.json"
            (pack / "ggml-cuda.dll").write_bytes(b"MZ")
            arches = shared.plan("cuda", self.rows)
            file.write_text(
                json.dumps(
                    {
                        "target": "x86_64-pc-windows-msvc",
                        "topology": "neutral-backend-dl",
                        "host_abi": {"schema_version": 4, "ggml_revision": "a" * 40,
                                     "ggml_host_surface_sha256": shared.SCREENED_SURFACE},
                        "providers": {"cuda": True},
                        "backend_targets": {"cuda": ["sm_" + a for a in arches]},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(shared.verify_pack(pack, "cuda", arches)), 64)
            with patch.object(shared, "SCREENED_SURFACE", "b" * 64), self.assertRaises(ValueError):
                shared.verify_pack(pack, "cuda", arches)
            with self.assertRaises(ValueError):
                shared.verify_pack(
                    pack, "cuda", shared.plan("cuda", self.rows, cuda_control="86")
                )
