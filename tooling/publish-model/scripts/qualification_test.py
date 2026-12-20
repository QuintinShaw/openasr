import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import _manifest
import qualification as gate


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


class QualificationTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.row = dict(
            id="new-model",
            family="new-family",
            kind="asr-model",
            public=True,
            hf_revision=sha("upstream")[:40],
            quants=[dict(quant="fp16", sha256=sha("pack"))],
        )
        self.inventory = dict(
            families=[
                dict(
                    catalog_family_id="new-family",
                    execution=dict(
                        execution_capabilities=dict(
                            cpu=True,
                            providers=[
                                dict(provider=p, full_device=True)
                                for p in ("metal", "cuda", "vulkan", "hip")
                            ],
                        )
                    ),
                )
            ]
        )
        self.runs = {
            k: dict(
                backend=k.split("/")[1],
                fallback=False,
                real_weights=True,
                golden_match=True,
                peak_bytes=250,
                rtf=0.4,
                device="fixture",
                quality_error=0,
                log_sha256=sha(k),
                utilization_pct=75,
            )
            for k in gate.REQUIRED
        }
        self.quant = dict(
            sha256=sha("pack"),
            runs=self.runs,
            comparison_lane="linux/cuda",
            peer="reference",
            comparison={
                m: dict(limit=v)
                for m, v in (("quality_error", 0), ("rtf", 0.4), ("peak_bytes", 250))
            },
        )
        self.receipt = dict(
            self.row,
            case="new-family",
            golden_sha256=sha("reference"),
            quants=dict(fp16=self.quant),
        )
        self.receipt_path = (
            self.root / "tooling/publish-model/qualification/new-model.json"
        )
        self.receipt_path.parent.mkdir(parents=True)
        self.golden = (
            self.root / "tooling/family-regression/goldens/new-family/golden.txt"
        )
        self.golden.parent.mkdir(parents=True)
        self.golden.write_text("reference")

    def check(self):
        (self.root / "tooling/model-family-inventory.v1.json").write_text(
            json.dumps(self.inventory)
        )
        self.receipt_path.write_text(json.dumps(self.receipt))
        gate.check_candidate(self.row, self.root)

    def test_new_family_and_capability_do_not_need_a_prior_public_listing(self):
        self.check()
        self.row["kind"] = self.receipt["kind"] = "capability-pack"
        self.inventory["families"] = []
        self.check()
        del self.runs["windows/hip"]
        with self.assertRaises(ValueError):
            self.check()

    def test_cpu_only_is_an_intermediate_milestone(self):
        self.inventory["families"][0]["execution"]["execution_capabilities"][
            "providers"
        ] = []
        with self.assertRaisesRegex(ValueError, "GPU support"):
            self.check()

    def test_bad_run_cannot_hide_behind_passing_cpu(self):
        for key, value in (
            ("backend", "cpu"),
            ("fallback", True),
            ("golden_match", False),
            ("real_weights", False),
            ("rtf", float("nan")),
            ("log_sha256", ""),
            ("log_sha256", sha("linux/cpu")),
            ("device", " "),
            ("peak_bytes", 0),
            ("utilization_pct", 0),
        ):
            with self.subTest(key=key):
                self.runs["linux/cuda"] = dict(self.runs["linux/cuda"], **{key: value})
                with self.assertRaises(ValueError):
                    self.check()
                self.setUpRun()

    def setUpRun(self):
        self.runs["linux/cuda"] = dict(
            self.runs["windows/cuda"], log_sha256=sha("linux/cuda")
        )

    def test_quant_revision_pack_and_quality_binding(self):
        for key in ("id", "family", "kind", "hf_revision"):
            with (
                self.subTest(key=key),
                patch.dict(self.receipt, {key: "stale"}),
                self.assertRaises(ValueError),
            ):
                self.check()
        with patch.dict(self.quant, sha256=sha("other")), self.assertRaises(ValueError):
            self.check()
        with (
            patch.dict(self.runs["linux/cuda"], rtf=1.1),
            self.assertRaises(ValueError),
        ):
            self.check()
        self.row["quants"].append(dict(quant="q8_0", sha256=sha("q8")))
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_case_and_updated_evidence(self):
        with patch.dict(self.receipt, case="unrelated"), self.assertRaises(ValueError):
            self.check()
        self.check()
        self.golden.write_text("changed")
        old = dict(models=[self.row])
        with self.assertRaises(ValueError):
            gate.check_delta(old, old, self.root)

    def test_stale_golden_or_duplicate_measurement_fails(self):
        self.golden.write_text("new output")
        with self.assertRaises(ValueError):
            self.check()
        self.golden.write_text('{"rtf":0,"rtf":1}')
        with self.assertRaises(ValueError):
            gate.read(self.golden)

    def test_catalog_delta(self):
        old = dict(models=[self.row])
        gate.check_delta(old, old, self.root)
        gate.check_delta(
            old, dict(models=[dict(self.row, display_name="Rename")]), self.root
        )
        gate.check_delta(
            dict(models=[]), dict(models=[dict(self.row, public=False)]), self.root
        )
        new = copy.deepcopy(old)
        new["models"][0]["quants"][0]["sha256"] = sha("changed")
        self.check()
        with self.assertRaises(ValueError):
            gate.check_delta(old, new, self.root)
        with self.assertRaises(ValueError):
            gate.check_delta(dict(models=[]), new, self.root)

    def test_manifest_stops_before_network_or_write(self):
        with (
            patch.object(
                _manifest,
                "load_publish_catalog",
                return_value={"new-model": {"release_public": True}},
            ),
            patch.object(_manifest, "build_catalog_model", return_value=self.row),
            patch.object(
                _manifest, "check_candidate", side_effect=ValueError("missing run")
            ),
            patch.object(_manifest, "validate_public_model") as network,
            patch.object(_manifest, "atomic_write_json") as write,
        ):
            with self.assertRaisesRegex(SystemExit, "missing run"):
                _manifest.main(["new-model", "--public"])
            network.assert_not_called()
            write.assert_not_called()
